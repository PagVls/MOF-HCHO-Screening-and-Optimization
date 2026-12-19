"""Reproduce the Paper4 log-scale regressions and export test predictions."""
import argparse
from pathlib import Path
from typing import List, Tuple
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GridSearchCV
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBRegressor

ROOT = Path(__file__).resolve().parents[1]
RANDOM_STATE, RF_RANDOM_STATE, ANN_RANDOM_STATE = 42, 1, 1
# =============================================================================
# XGB: 9 dims, 2^7 * 3 * 3 = 1152 combinations
XGB_PARAM_GRID = {
    "max_depth": [4, 7],
    "n_estimators": [1000, 3000],
    "learning_rate": [0.01, 0.03],
    "subsample": [0.8, 1.0],
    "colsample_bytree": [0.8, 1.0],
    "reg_alpha": [0.0, 0.1],
    "reg_lambda": [1.0, 3.0],
    "gamma": [0.0, 0.1, 0.3],
    "min_child_weight": [1, 3, 5],
}

# RF: 4 dims, 6 * 2 * 10 * 9 = 1080 combinations
RF_PARAM_GRID = {
    "n_estimators": [10, 20, 50, 100, 200, 300],
    "criterion": ["squared_error", "absolute_error"],
    "min_samples_leaf": list(range(1, 11)),
    "min_samples_split": list(range(2, 11)),
}


# -----------------------------------------------------------------------------
# ANN: reduced and stabilized parameter space
# -----------------------------------------------------------------------------
# Hidden-layer architectures:
#   layers  = 1..5
#   neurons = [8, 16, 24, 32, 40, 48, 56, 64]
# => 5 * 8 = 40 architectures
#
# Total combinations:
#   40 * 4 activations * 2 solvers * 3 learning rates = 960 combos / target
# 5-fold CV => 4800 fits / target
ANN_HIDDEN_LAYER_SIZES: List[Tuple[int, ...]] = [
    tuple([n_neurons] * n_layers)
    for n_layers in range(1, 6)
    for n_neurons in (8, 16, 24, 32, 40, 48, 56, 64)
]

ANN_PARAM_GRID = {
    "ann__hidden_layer_sizes": ANN_HIDDEN_LAYER_SIZES,
    "ann__activation": ["identity", "logistic", "tanh", "relu"],
    "ann__solver": ["sgd", "adam"],
    "ann__learning_rate_init": [0.01, 0.001, 0.0001],
}


# ANN fixed parameters (same as original ANN-only script)
ANN_FIXED_PARAMS = dict(
    alpha=0.0001,
    batch_size="auto",
    learning_rate="constant",
    power_t=0.5,
    max_iter=10000,
    shuffle=True,
    random_state=ANN_RANDOM_STATE,
    tol=0.0001,
    verbose=False,
    warm_start=False,
    momentum=0.9,
    nesterovs_momentum=True,
    early_stopping=False,
    validation_fraction=0.1,
    beta_1=0.9,
    beta_2=0.999,
    epsilon=1e-08,
    n_iter_no_change=10,
    max_fun=15000,
)


def make_xgb() -> XGBRegressor:
    return XGBRegressor(
        objective="reg:squarederror",
        tree_method="hist",
        random_state=RANDOM_STATE,
        n_jobs=1,
        verbosity=0,
    )


def make_rf() -> RandomForestRegressor:
    return RandomForestRegressor(
        max_depth=None,
        min_weight_fraction_leaf=0.0,
        max_features=1.0,
        max_leaf_nodes=None,
        min_impurity_decrease=0.0,
        bootstrap=True,
        oob_score=False,
        n_jobs=1,
        random_state=RF_RANDOM_STATE,
        verbose=0,
        warm_start=False,
        ccp_alpha=0.0,
        max_samples=None,
    )


def make_ann_pipeline() -> Pipeline:
    """ANN uses StandardScaler to avoid SGD divergence on extreme values."""
    return Pipeline(
        steps=[
            ("scaler", StandardScaler()),
            ("ann", MLPRegressor(**ANN_FIXED_PARAMS)),
        ]
    )


def get_estimator_and_space(model_name: str):
    if model_name == "XGB":
        return make_xgb(), XGB_PARAM_GRID
    if model_name == "RF":
        return make_rf(), RF_PARAM_GRID
    if model_name == "ANN":
        return make_ann_pipeline(), ANN_PARAM_GRID
    raise ValueError(f"Unsupported model: {model_name}")


FEATURES = ['GSA', 'KHCHO', 'Qst', 'metal charge mean', 'min negative charge', 'VF', 'LCD', 'mc-Z-3-all', 'D_mc-Z-3-all', 'D_mc-Z-2-all', 'D_mc-Z-1-all', 'mc-chi-3-all', 'mc-Z-1-all', 'mc-Z-0-all', 'D_mc-chi-2-all', 'f-lig-Z-2', 'f-lig-I-0', 'func-S-1-all']
MODEL_COLUMNS = ['GSA', 'KHCHO', 'Qst', 'Metal_charge_mean', 'min_negative_charge', 'VF', 'LCD', 'RAC__metal__metal_056', 'RAC__metal__metal_016', 'RAC__metal__metal_015', 'RAC__metal__metal_014', 'RAC__metal__metal_060', 'RAC__metal__metal_054', 'RAC__metal__metal_053', 'RAC__metal__metal_019', 'RAC__linker__linker_063', 'RAC__linker__linker_049', 'RAC__functional_group__functional_group_030']

# Best configurations recorded by the integrated five-fold search.
BEST = {}
for target, col, trees, criterion, split, width, depth, rate in [
    ("NHCHO", .8, 3000, "absolute_error", 3, 40, 5, .01),
    ("Selectivity", 1., 1000, "squared_error", 2, 64, 4, .001),
]:
    BEST[target] = {
        "XGB": dict(colsample_bytree=col, gamma=0., learning_rate=.03,
                    max_depth=4, min_child_weight=1, n_estimators=trees,
                    reg_alpha=0., reg_lambda=1., subsample=.8),
        "RF": dict(criterion=criterion, min_samples_leaf=1,
                   min_samples_split=split, n_estimators=200),
        "ANN": dict(ann__activation="logistic", ann__hidden_layer_sizes=(width,)*depth,
                    ann__learning_rate_init=rate, ann__solver="adam"),
    }


def dataset():
    raw = pd.read_csv(ROOT / "Data/MOF738_Dataset.csv")
    data = raw.dropna(subset=["ML_order"]).sort_values("ML_order").reset_index(drop=True)
    assert len(raw) == raw.MOF.nunique() == 738
    assert data.ML_split.tolist() == ["Train"]*580 + ["Test"]*145
    assert (data[["NHCHO", "Selectivity"]] > 0).all().all()
    X = data[FEATURES].astype(float)
    X = X.fillna(X.iloc[:580].median())
    np.testing.assert_allclose(X.KHCHO, data.KHCHO_ML_input, rtol=1e-9)
    X.columns = MODEL_COLUMNS
    return data, X


def fit(X, data, target, name, search=False, jobs=1):
    model, grid = get_estimator_and_space(name)
    if search:
        model = GridSearchCV(model, grid, scoring="r2", cv=5, error_score="raise", n_jobs=jobs)
    else:
        model.set_params(**BEST[target][name])
    model.fit(X.iloc[:580], np.log10(data[target].values[:580]))
    if search:
        print(model.best_params_, model.best_score_)
        return model.best_estimator_
    return model


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--search", action="store_true", help="Repeat the expensive original grid search")
    parser.add_argument("--jobs", type=int, default=1)
    args = parser.parse_args()
    data, X = dataset()
    out = ROOT / "Results"
    out.mkdir(exist_ok=True)
    rows = []
    predictions = data[["MOF", "ML_split"]].copy()
    for target in BEST:
        predictions[target] = data[target]
        for name in BEST[target]:
            model = fit(X, data, target, name, args.search, args.jobs)
            pred = model.predict(X)
            predictions[f"{target}_{name}_log10"] = pred
            for part in ["Train", "Test"]:
                mask = data.ML_split == part
                y, p = np.log10(data.loc[mask, target]), pred[mask]
                rows.append([target, name, part, r2_score(y,p),
                             np.sqrt(mean_squared_error(y,p)), mean_absolute_error(y,p)])
    metrics = pd.DataFrame(rows, columns=["Target","Model","Split","R2","RMSE","MAE"])
    print(metrics.to_string(index=False))
    metrics.to_csv(out / "metrics.csv", index=False)
    predictions.to_csv(out / "predictions.csv", index=False)
