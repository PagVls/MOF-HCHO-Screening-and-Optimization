This repository contains the datasets and scripts supporting the paper "Integrated Computational Screening and Genetic-Algorithm-Assisted Optimization of Water-Stable Metal–Organic Frameworks for Formaldehyde Capture".

Data and Python workflows for screening water-stable, hydrophobic metal-organic frameworks for formaldehyde capture at 298 K, 1 bar and 100 ppm HCHO. Of the 738 screened MOFs, 13 had zero HCHO uptake and zero selectivity and were excluded before the log₁₀ transformation, leaving 725 MOFs for machine learning (580 training and 145 test samples) and subsequent genetic algorithm (GA) optimization. The GA optimizes virtual descriptor vectors. Its predictions do not establish the existence or simulated performance of a crystal.

## Data

- [MOF738_Dataset.csv](Data/MOF738_Dataset.csv) contains one row per screened MOF. Join by `MOF`. Identifiers, structure metadata, water stability, hydrophobicity classes and the Figure 4/5 indicators are supplied for analysis. The 18 predictors consist of the seven columns from `min negative charge` through `GSA` and the next eleven RACs. The code fixes their model order explicitly. No identifiers, flags or targets enter the predictor matrix.
- Dry gas mole fractions are 0.7808 N2, 0.2191 O2 and 0.0001 HCHO. `NHCHO` is uptake in mol/kg. `Selectivity` is dimensionless HCHO/(N2 + O2) selectivity. TSN is uptake times log10(selectivity) in mol/kg. TSN and the legacy TSC field retain the source values. Neither is a regression target. KHCHO is in mol/(kg Pa), Qst in kJ/mol with its original sign, GSA in m²/g and LCD in Å. VF is dimensionless.
- [Humidity_Results.csv](Data/Humidity_Results.csv) covers the ten highest dry TSN candidates. Each RH prefix identifies the percentage relative humidity. Columns report uptake, selectivity and TSN at 20%, 50% and 80% RH. Dry TSN is retained at Figure 9 precision. Mean and sample SD summarize all four conditions. No humidity values are inferred for other MOFs.

## Run from the repository root

Use Python 3.10 in a clean environment. The reference run used Python 3.10.20 on Windows.

```bash
python -m pip install -r requirements.txt
python Code/Machine_Learning.py
```

This refits all six models with archived best parameters. See `Results/metrics.csv` and `Results/predictions.csv`. To repeat the original expensive five-fold search, run `python Code/Machine_Learning.py --search --jobs 2`. Both modes write the same output filenames. The GA script independently refits XGB for uptake and RF for selectivity using the training set.

For GA, download **models.zip** from [Terrones et al., WS24 v2](https://zenodo.org/records/12110918). Extract it and point `--ws-dir` to the directory containing both `water_model.pkl` and `water_scaler.pkl`. Use trusted files only. The script checks the study file hashes before loading them.

```bash
python Code/GA_Optimization.py --ws-dir ./models --quick
python Code/GA_Optimization.py --ws-dir ./models
```

Quick mode checks two generations per target in `Results/quick`. The full run writes initial populations, per-run histories and ranked optima under `Results/GA`. Generation 0 denotes the starting population. The GA uses all 725 descriptor vectors to define the search bounds and select the initial population. It runs 10 times per target for 300 generations each and reports optima with predicted water stability ≥ 0.70.

## Sources and rights

See [CoRE MOF DB](https://doi.org/10.1016/j.matt.2025.102140) and the [WS24 model paper](https://doi.org/10.1021/jacs.4c05879). The external models are distributed separately by their authors. See [LICENSE](LICENSE) for the current rights notice.
