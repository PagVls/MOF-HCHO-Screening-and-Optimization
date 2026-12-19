"""Constrained descriptor optimization using the Figure 7 algorithm."""
from __future__ import annotations
import argparse
import hashlib
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import numpy as np
import pandas as pd
import joblib
from Machine_Learning import ROOT, dataset, fit, MODEL_COLUMNS

TARGET_SETTINGS = {
    t: dict(num_generations=300, log_column=f"log10_{t}", raw_column=t)
    for t in ["NHCHO", "Selectivity"]
}
USER_NHCHO_GA_MODEL = "XGB"
USER_SELECTIVITY_GA_MODEL = "RF"
USER_TOP_FRACTION = 0.05
USER_RANDOM_REMAIN_FRACTION = 0.05
USER_INITIAL_POPULATION_RANDOM_STATE = 2027
USER_NHCHO_NUM_GENERATIONS = 300
USER_SELECTIVITY_NUM_GENERATIONS = 300
USER_NUM_PARENTS_MATING = 20
USER_NUM_GA_RUNS = 10
USER_GA_RANDOM_STATE_BASE = 2026
USER_CROSSOVER_PROBABILITY = 1.0
USER_MUTATION_PROBABILITY = 0.5
USER_MUTATION_NUM_GENES = 1
USER_KEEP_ELITISM = 1
USER_PWATER_THRESHOLD = 0.70
FEATURE_ORDER: List[str] = [
    "GSA",
    "KHCHO",
    "Qst",
    "Metal_charge_mean",
    "min_negative_charge",
    "VF",
    "LCD",
    "RAC__metal__metal_056",
    "RAC__metal__metal_016",
    "RAC__metal__metal_015",
    "RAC__metal__metal_014",
    "RAC__metal__metal_060",
    "RAC__metal__metal_054",
    "RAC__metal__metal_053",
    "RAC__metal__metal_019",
    "RAC__linker__linker_063",
    "RAC__linker__linker_049",
    "RAC__functional_group__functional_group_030",
]
DISPLAY_NAMES: Dict[str, str] = {
    "GSA": "GSA",
    "KHCHO": "KHCHO",
    "Qst": "Qst",
    "Metal_charge_mean": "Metal charge mean",
    "min_negative_charge": "min negative charge",
    "VF": "VF",
    "LCD": "LCD",
    "RAC__metal__metal_056": "mc-Z-3",
    "RAC__metal__metal_016": "Dmc-Z-3",
    "RAC__metal__metal_015": "Dmc-Z-2",
    "RAC__metal__metal_014": "Dmc-Z-1",
    "RAC__metal__metal_060": "mc-χ-3",
    "RAC__metal__metal_054": "mc-Z-1",
    "RAC__metal__metal_053": "mc-Z-0",
    "RAC__metal__metal_019": "Dmc-χ-2",
    "RAC__linker__linker_063": "f-lig-Z-2",
    "RAC__linker__linker_049": "f-lig-I-0",
    "RAC__functional_group__functional_group_030": "func-S-1",
}
WATER_MODEL_FEATURE_ORDER: List[str] = [
    "mc-Z-3-all",
    "D_mc-Z-3-all",
    "D_mc-Z-2-all",
    "D_mc-Z-1-all",
    "mc-chi-3-all",
    "mc-Z-1-all",
    "mc-Z-0-all",
    "D_mc-chi-2-all",
    "f-lig-Z-2",
    "GSA",
    "f-lig-I-0",
    "func-S-1-all",
]
WATER_FEATURE_TO_FINAL_ML_COLUMN: Dict[str, str] = {
    "mc-Z-3-all": "RAC__metal__metal_056",
    "D_mc-Z-3-all": "RAC__metal__metal_016",
    "D_mc-Z-2-all": "RAC__metal__metal_015",
    "D_mc-Z-1-all": "RAC__metal__metal_014",
    "mc-chi-3-all": "RAC__metal__metal_060",
    "mc-Z-1-all": "RAC__metal__metal_054",
    "mc-Z-0-all": "RAC__metal__metal_053",
    "D_mc-chi-2-all": "RAC__metal__metal_019",
    "f-lig-Z-2": "RAC__linker__linker_063",
    "GSA": "GSA",
    "f-lig-I-0": "RAC__linker__linker_049",
    "func-S-1-all": "RAC__functional_group__functional_group_030",
}
GA_TOP_FRACTION = USER_TOP_FRACTION
GA_RANDOM_REMAIN_FRACTION = USER_RANDOM_REMAIN_FRACTION
INITIAL_POPULATION_RANDOM_STATE = USER_INITIAL_POPULATION_RANDOM_STATE
GA_NUM_PARENTS_MATING = USER_NUM_PARENTS_MATING
GA_PARENT_SELECTION_TYPE = "sss"
GA_CROSSOVER_TYPE = "single_point"
GA_CROSSOVER_PROBABILITY = USER_CROSSOVER_PROBABILITY
GA_MUTATION_TYPE = "random_uniform_within_gene_space"
GA_MUTATION_NUM_GENES = USER_MUTATION_NUM_GENES
GA_MUTATION_PROBABILITY = USER_MUTATION_PROBABILITY
GA_KEEP_ELITISM = USER_KEEP_ELITISM
N_GA_RUNS = USER_NUM_GA_RUNS
GA_RANDOM_STATE_BASE = USER_GA_RANDOM_STATE_BASE
PWATER_THRESHOLD = USER_PWATER_THRESHOLD
INITIAL_REAL_PWATER_THRESHOLD = PWATER_THRESHOLD
FINAL_PWATER_THRESHOLD = PWATER_THRESHOLD
EPSILON_START = PWATER_THRESHOLD
EPSILON_FINAL = PWATER_THRESHOLD


def get_num_generations(target_name: str) -> int:
    if target_name not in TARGET_SETTINGS:
        raise KeyError(f"未知目标：{target_name}")

    value = int(
        TARGET_SETTINGS[target_name]["num_generations"]
    )

    if value < 1:
        raise ValueError(
            f"{target_name} 的迭代代数必须 >= 1，当前值：{value}"
        )

    return value


@dataclass
class GARunResult:
    run: int
    random_state: int
    best_vector: np.ndarray
    best_score_log10: float
    best_pwater: float
    best_generation: int
    history: pd.DataFrame


def inverse_log10(value):
    arr = np.asarray(value, dtype=float)
    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        raw = np.power(10.0, arr)
    return raw


def predict_target_log10(model, x: pd.DataFrame) -> np.ndarray:
    return np.asarray(model.predict(x[FEATURE_ORDER]), dtype=float).reshape(-1)


def make_water_input(x_18: pd.DataFrame) -> pd.DataFrame:
    missing = sorted(
        set(WATER_FEATURE_TO_FINAL_ML_COLUMN.values()) - set(x_18.columns)
    )
    if missing:
        raise KeyError(f"18 描述符中缺少 Pwater 模型所需列：{missing}")

    frame = pd.DataFrame(
        {
            water_feature: x_18[final_ml_column].to_numpy(dtype=float)
            for water_feature, final_ml_column
            in WATER_FEATURE_TO_FINAL_ML_COLUMN.items()
        }
    )
    return frame[WATER_MODEL_FEATURE_ORDER]


def positive_class_index(model, n_probability_columns: int) -> int:
    classes = getattr(model, "classes_", None)
    if classes is None:
        return n_probability_columns - 1

    classes_as_text = [str(item).strip().lower() for item in classes]
    for token in ("1", "true", "stable", "water-stable", "water_stable"):
        if token in classes_as_text:
            return classes_as_text.index(token)

    try:
        numeric_classes = np.asarray(classes).astype(float)
        matches = np.where(numeric_classes == 1.0)[0]
        if matches.size:
            return int(matches[0])
    except (TypeError, ValueError):
        pass

    return n_probability_columns - 1


def predict_pwater(
    x_18: pd.DataFrame,
    water_model,
    water_scaler,
) -> np.ndarray:
    water_input = make_water_input(x_18)

    if water_scaler is not None:
        try:
            transformed = water_scaler.transform(water_input.to_numpy(dtype=float))
        except Exception:
            transformed = water_scaler.transform(water_input.to_numpy(dtype=float))
    else:
        transformed = water_input

    if hasattr(water_model, "predict_proba"):
        probabilities = np.asarray(
            water_model.predict_proba(transformed),
            dtype=float,
        )
        if probabilities.ndim != 2 or probabilities.shape[1] < 2:
            raise ValueError("water_model.predict_proba 输出不是二分类概率矩阵。")
        index = positive_class_index(water_model, probabilities.shape[1])
        pwater = probabilities[:, index]

    elif hasattr(water_model, "decision_function"):
        decision = np.asarray(
            water_model.decision_function(transformed),
            dtype=float,
        ).reshape(-1)
        decision = np.clip(decision, -700.0, 700.0)
        pwater = 1.0 / (1.0 + np.exp(-decision))

    else:
        prediction = np.asarray(
            water_model.predict(transformed),
            dtype=float,
        ).reshape(-1)
        if np.min(prediction) < 0.0 or np.max(prediction) > 1.0:
            raise ValueError(
                "水稳定性模型没有 predict_proba，且 predict 输出不在 [0,1]。"
            )
        pwater = prediction

    return np.clip(np.asarray(pwater, dtype=float), 0.0, 1.0)


def pwater_pass(pwater: np.ndarray, threshold: float) -> np.ndarray:
    # WS >= threshold
    return np.asarray(pwater, dtype=float) >= threshold


def build_gene_space(
    real_features: pd.DataFrame,
) -> Tuple[np.ndarray, np.ndarray, str]:
    lower = real_features[FEATURE_ORDER].min(axis=0).to_numpy(dtype=float)
    upper = real_features[FEATURE_ORDER].max(axis=0).to_numpy(dtype=float)

    if not np.isfinite(lower).all() or not np.isfinite(upper).all():
        raise ValueError("gene space min/max 中存在 NaN 或无穷值。")

    zero_width = np.isclose(lower, upper)
    if zero_width.any():
        names = [FEATURE_ORDER[i] for i in np.where(zero_width)[0]]
        raise ValueError(f"以下描述符 min=max，无法执行 GA：{names}")

    parts = []
    for index, feature in enumerate(FEATURE_ORDER):
        parts.append(
            f"{DISPLAY_NAMES[feature]}:"
            "{"
            f"'low':{lower[index]:.10g},"
            f"'high':{upper[index]:.10g}"
            "}"
        )

    return lower, upper, "[" + ", ".join(parts) + "]"


def select_initial_population(
    data: pd.DataFrame,
    target_predictions_log10: np.ndarray,
    real_pwater: np.ndarray,
    target_name: str,
) -> Tuple[np.ndarray, pd.DataFrame, np.ndarray, np.ndarray]:
    stable_mask = pwater_pass(real_pwater, INITIAL_REAL_PWATER_THRESHOLD)
    stable_indices = np.where(stable_mask)[0]

    if stable_indices.size < GA_NUM_PARENTS_MATING:
        raise ValueError(
            f"{target_name} 中 WS >= {INITIAL_REAL_PWATER_THRESHOLD:.2f} "
            f"的真实 MOF 数量少于 num_parents_mating。\n"
            f"满足条件 MOF 数：{stable_indices.size}\n"
            f"num_parents_mating：{GA_NUM_PARENTS_MATING}"
        )

    stable_predictions = target_predictions_log10[stable_indices]
    order = stable_indices[np.argsort(stable_predictions)[::-1]]

    top_n = max(1, int(math.ceil(len(order) * GA_TOP_FRACTION)))
    top_indices = order[:top_n]
    remaining_indices = order[top_n:]

    random_n = int(
        math.ceil(len(remaining_indices) * GA_RANDOM_REMAIN_FRACTION)
    )
    random_n = min(random_n, len(remaining_indices))

    rng = np.random.default_rng(INITIAL_POPULATION_RANDOM_STATE)
    if random_n > 0:
        random_indices = rng.choice(
            remaining_indices,
            size=random_n,
            replace=False,
        )
    else:
        random_indices = np.array([], dtype=int)

    selected_indices = np.concatenate([top_indices, random_indices])

    if len(selected_indices) < GA_NUM_PARENTS_MATING:
        needed = GA_NUM_PARENTS_MATING - len(selected_indices)
        unused = np.setdiff1d(
            stable_indices,
            selected_indices,
            assume_unique=False,
        )
        if len(unused) < needed:
            raise ValueError("无法构建不少于 num_parents_mating 个个体的初始种群。")
        extra = rng.choice(unused, size=needed, replace=False)
        random_indices = np.concatenate([random_indices, extra])
        selected_indices = np.concatenate([selected_indices, extra])

    selection_type = np.full(len(data), "Not_Selected", dtype=object)
    selection_type[top_indices] = f"Top_{GA_TOP_FRACTION:.0%}"
    selection_type[random_indices] = (
        f"Random_{GA_RANDOM_REMAIN_FRACTION:.0%}_of_Remaining"
    )

    settings = TARGET_SETTINGS[target_name]
    selected_table = pd.DataFrame(
        {
            "MOF": data.loc[selected_indices, "MOF"].to_numpy(),
            "Selection_Type": selection_type[selected_indices],
            str(settings["log_column"]): target_predictions_log10[selected_indices],
            str(settings["raw_column"]): inverse_log10(
                target_predictions_log10[selected_indices]
            ),
            "Pwater": real_pwater[selected_indices],
        }
    )

    initial_population = data.loc[
        selected_indices,
        FEATURE_ORDER,
    ].to_numpy(dtype=float)

    return initial_population, selected_table, top_indices, random_indices


def progressive_epsilon(generation: int) -> float:
    return float(PWATER_THRESHOLD)


def evaluate_population(
    population: np.ndarray,
    target_model,
    water_model,
    water_scaler,
) -> Tuple[np.ndarray, np.ndarray]:
    x_frame = pd.DataFrame(population, columns=FEATURE_ORDER)
    scores_log10 = predict_target_log10(target_model, x_frame)
    pwater = predict_pwater(x_frame, water_model, water_scaler)
    return scores_log10, pwater


def ranked_indices(
    scores_log10: np.ndarray,
    pwater: np.ndarray,
    epsilon: float,
) -> np.ndarray:
    feasible = pwater_pass(pwater, epsilon)
    feasible_indices = np.where(feasible)[0]
    infeasible_indices = np.where(~feasible)[0]

    if feasible_indices.size:
        feasible_sorted = feasible_indices[
            np.argsort(scores_log10[feasible_indices])[::-1]
        ]
    else:
        feasible_sorted = np.array([], dtype=int)

    if infeasible_indices.size:
        local_order = np.lexsort(
            (
                -scores_log10[infeasible_indices],
                -pwater[infeasible_indices],
            )
        )
        infeasible_sorted = infeasible_indices[local_order]
    else:
        infeasible_sorted = np.array([], dtype=int)

    return np.concatenate([feasible_sorted, infeasible_sorted])


def make_next_population(
    population: np.ndarray,
    ranking: np.ndarray,
    lower: np.ndarray,
    upper: np.ndarray,
    rng: np.random.Generator,
) -> np.ndarray:
    population_size, n_genes = population.shape
    parent_count = min(GA_NUM_PARENTS_MATING, population_size)
    parent_pool = population[ranking[:parent_count]].copy()

    elite_count = min(GA_KEEP_ELITISM, population_size)
    next_population: List[np.ndarray] = [
        population[index].copy() for index in ranking[:elite_count]
    ]

    while len(next_population) < population_size:
        parent_a = parent_pool[int(rng.integers(0, parent_count))]
        parent_b = parent_pool[int(rng.integers(0, parent_count))]

        if (
            rng.random() <= GA_CROSSOVER_PROBABILITY
            and n_genes > 1
        ):
            point = int(rng.integers(1, n_genes))
            child = np.concatenate([parent_a[:point], parent_b[point:]])
        else:
            child = parent_a.copy()

        if rng.random() <= GA_MUTATION_PROBABILITY:
            mutation_genes = rng.choice(
                n_genes,
                size=min(GA_MUTATION_NUM_GENES, n_genes),
                replace=False,
            )
            for gene_index in np.atleast_1d(mutation_genes):
                idx = int(gene_index)
                child[idx] = rng.uniform(lower[idx], upper[idx])

        child = np.clip(child, lower, upper)
        next_population.append(child.astype(float, copy=False))

    return np.asarray(next_population, dtype=float)


def run_one_ga(
    run_number: int,
    initial_population: np.ndarray,
    lower: np.ndarray,
    upper: np.ndarray,
    target_model,
    water_model,
    water_scaler,
    target_name: str,
) -> GARunResult:
    random_state = GA_RANDOM_STATE_BASE + run_number - 1
    rng = np.random.default_rng(random_state)

    num_generations = get_num_generations(target_name)

    population = initial_population.copy()
    rng.shuffle(population, axis=0)

    best_vector: Optional[np.ndarray] = None
    best_score_log10 = -np.inf
    best_pwater = -np.inf
    best_generation = 0
    history_rows: List[Dict[str, float]] = []

    history_best_column = f"Global_Best_Final_Feasible_log10_{target_name}"
    history_current_column = f"Current_Feasible_Best_log10_{target_name}"

    for generation in range(0, num_generations + 1):
        epsilon = progressive_epsilon(generation)
        scores_log10, pwater = evaluate_population(
            population,
            target_model,
            water_model,
            water_scaler,
        )

        final_feasible_mask = pwater_pass(pwater, FINAL_PWATER_THRESHOLD)
        final_feasible_indices = np.where(final_feasible_mask)[0]

        if final_feasible_indices.size:
            local_best = final_feasible_indices[
                int(np.argmax(scores_log10[final_feasible_indices]))
            ]
            candidate_score = float(scores_log10[local_best])
            candidate_pwater = float(pwater[local_best])

            if (
                candidate_score > best_score_log10
                or (
                    np.isclose(candidate_score, best_score_log10)
                    and candidate_pwater > best_pwater
                )
            ):
                best_vector = population[local_best].copy()
                best_score_log10 = candidate_score
                best_pwater = candidate_pwater
                best_generation = generation

        current_feasible = pwater_pass(pwater, epsilon)
        current_best = (
            float(np.max(scores_log10[current_feasible]))
            if current_feasible.any()
            else float("nan")
        )

        history_rows.append(
            {
                "Generation": generation,
                "Epsilon": epsilon,
                history_current_column: current_best,
                history_best_column: (
                    best_score_log10
                    if np.isfinite(best_score_log10)
                    else np.nan
                ),
                f"Global_Best_Final_Feasible_RAW_{target_name}": (
                    float(inverse_log10(best_score_log10))
                    if np.isfinite(best_score_log10)
                    else np.nan
                ),
                "Global_Best_Final_Feasible_Pwater": (
                    best_pwater if np.isfinite(best_pwater) else np.nan
                ),
                "Current_Epsilon_Feasible_Count": int(current_feasible.sum()),
                "Current_Final_Feasible_Count": int(final_feasible_mask.sum()),
            }
        )

        if generation == num_generations:
            break

        ranking = ranked_indices(scores_log10, pwater, epsilon)
        population = make_next_population(
            population=population,
            ranking=ranking,
            lower=lower,
            upper=upper,
            rng=rng,
        )

    if best_vector is None:
        raise RuntimeError(
            f"{target_name} Run {run_number} 在全部代数中没有找到 "
            f"WS >= {FINAL_PWATER_THRESHOLD:.2f} 的候选。"
        )

    return GARunResult(
        run=run_number,
        random_state=random_state,
        best_vector=best_vector,
        best_score_log10=float(best_score_log10),
        best_pwater=float(best_pwater),
        best_generation=int(best_generation),
        history=pd.DataFrame(history_rows),
    )

WS_FILES = {'water_model.pkl': 'c67da12a5d2fd7b33e694d0e6d499d3c679afed28d0036dac2dad84df149d822', 'water_scaler.pkl': 'f26f0328017848a3581ca8c72085569c4d380b7ef9d836e650730621cec86c6a'}

def load_ws(directory, name):
    path = directory / name
    if hashlib.sha256(path.read_bytes()).hexdigest() != WS_FILES[name]:
        raise ValueError(f"WS24 file differs from the study version: {name}")
    return joblib.load(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ws-dir", required=True, type=Path)
    parser.add_argument("--quick", action="store_true", help="One two-generation smoke test per target")
    args = parser.parse_args()
    water, scaler = [load_ws(args.ws_dir, f) for f in WS_FILES]
    data, X = dataset()
    assert FEATURE_ORDER == MODEL_COLUMNS
    real = pd.concat([data[["MOF"]], X], axis=1)
    ws = predict_pwater(X, water, scaler)
    lower, upper, _ = build_gene_space(X)
    out = ROOT / "Results" / ("quick" if args.quick else "GA")
    out.mkdir(parents=True, exist_ok=True)
    for target, name in [("NHCHO", USER_NHCHO_GA_MODEL), ("Selectivity", USER_SELECTIVITY_GA_MODEL)]:
        if args.quick:
            TARGET_SETTINGS[target]["num_generations"] = 2
        model = fit(X, data, target, name)
        scores = predict_target_log10(model, X)
        initial, table, top, random = select_initial_population(real, scores, ws, target)
        print(target, "stable, top, random:", sum(ws>=.7), len(top), len(random), flush=True)
        table.to_csv(out / f"{target}_initial.csv", index=False)
        rows = []
        for i in range(1, 2 if args.quick else N_GA_RUNS+1):
            r = run_one_ga(i, initial, lower, upper, model, water, scaler, target)
            assert r.best_pwater >= FINAL_PWATER_THRESHOLD
            rows.append(dict(run=i, seed=r.random_state, generation=r.best_generation,
                             WS=r.best_pwater, log10_fitness=r.best_score_log10,
                             prediction=10**r.best_score_log10, **dict(zip(FEATURE_ORDER,r.best_vector))))
            r.history.to_csv(out / f"{target}_run{i}.csv", index=False)
        summary = pd.DataFrame(rows).sort_values(["log10_fitness","WS"], ascending=False)
        summary.to_csv(out / f"{target}_best.csv", index=False)
        print(summary.iloc[0,:6])


if __name__ == "__main__":
    main()
