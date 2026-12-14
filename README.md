# How the evaluation protocol changes model choice in fraud detection

Code and results for the paper

> A. Zholdas and A. Althonayan, "Benchmarking Machine Learning Models for Financial Fraud Detection on Global Transaction Datasets: How the Evaluation Protocol Changes Model Choice," submitted to the 2027 IEEE 4th International Student Conference on Digital Generation (IEEE DG 2027), Astana IT University, Kazakhstan.

Six classifiers (logistic regression, decision tree, random forest, XGBoost, LightGBM, MLP) are trained on two public transaction datasets, ULB and BankSim1. Every model uses the same preprocessing, hyperparameter grid and threshold selection. Each model is then evaluated under three validation protocols:

| Protocol | Description |
|---|---|
| P1 `random` | Stratified 5-fold cross-validation with shuffling. A stratified random 20% of each training fold is used for validation. |
| P2 `temporal` | The data are split into 6 equal time blocks. Fold *i* trains on blocks 0 … *i*−2, validates on block *i*−1 and tests on block *i*, giving 4 forward-chaining folds. |
| P3 `holdout` | Time-ordered split: the first 64% train, the next 16% validate and the last 20% test. Seeds 42, 1 and 2 are used for the stochastic models. |

Measures: ROC-AUC, PR-AUC (average precision), F1 and MCC at the validation-selected threshold, recall at an alert budget (0.1%, 0.5% and 1% of transactions), and amount-weighted savings with review cost *c* ∈ {1, 5, 10, 25}. Model rankings are compared with Kendall's τ-b. Pairwise PR-AUC differences on the hold-out are tested with a stratified paired bootstrap (2,000 resamples).

## Data

The datasets are not included in this repository, because their licences are set by Kaggle. Download them and put both CSV files in one folder, for example `data/`:

| Dataset | Source | File |
|---|---|---|
| ULB credit card fraud (284,807 transactions, 492 frauds) | https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud | `creditcard.csv` |
| BankSim1 (594,643 payments, 7,200 frauds) | https://www.kaggle.com/datasets/ealaxi/banksim1 | `bs140513_032310.csv` |

## Reproducing the results

```bash
pip install -r requirements.txt
export FD_WORKDIR=$PWD            # intermediate files go to $FD_WORKDIR/work/out
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1

python src/prep.py data                    # preprocessing -> work/out/cc.parquet, bs.parquet
python src/run_experiments.py ULB          # about 45 min on one CPU thread
python src/run_experiments.py BankSim1     # about 35 min on one CPU thread

cd results
python ../src/fd_final.py                  # fold metrics, summaries, rankings, Kendall tau, seeds
python ../src/fd_bootstrap.py              # paired bootstrap on the hold-out (Table V)
python ../src/matched_size.py fold_metrics.csv   # P1 vs temporal splits of similar training size
cd ..
python src/make_figures.py                 # Figures 1-3 -> figures/
```

The random seed is 42 unless stated otherwise. Hold-out models are not refitted on training plus validation data.

## Files

| Path | Contents |
|---|---|
| `src/prep.py` | ULB: removes 1,081 duplicate rows and adds hour of day and log(1 + Amount). BankSim1: encodes categorical columns and adds customer history features computed from past transactions only. |
| `src/fd_lib.py` | Models, grids, the three protocols, tuning on the validation set by PR-AUC, F1 threshold, and saving of fold predictions. |
| `src/fd_analysis.py` | Per-fold metrics: recall at budget, amount-weighted savings with a cost-minimising threshold, and the bootstrap helper. |
| `src/fd_final.py` | Writes the result tables listed below. |
| `src/fd_bootstrap.py` | Stratified paired bootstrap. Its weighted-AP implementation matches scikit-learn's `average_precision_score` exactly on unit weights. |
| `src/run_experiments.py` | Runs all protocols, models and seeds for one dataset (wrapper around `fd_lib.py`). |
| `src/make_figures.py` | Draws Figures 1–3 from `results/fold_metrics.csv`. |
| `src/matched_size.py` | Compares random CV with temporal splits whose training share is similar to P1's (64% vs 64% and 67%). |
| `results/fold_metrics.csv` | Every metric for every dataset × protocol × fold × seed × model. |
| `results/summary_by_protocol.csv` | Means and standard deviations over folds (Table III, Table VI). |
| `results/rankings.csv`, `results/kendall_tau.csv` | Rankings and Kendall τ-b against the P2/PR-AUC ranking, with p-values (Table IV). |
| `results/bootstrap_holdout.csv` | Hold-out PR-AUC differences with 95% intervals (Table V). |
| `results/optimism.csv`, `results/matched_training_size.csv` | Random-CV minus temporal PR-AUC (Section IV-A). |
| `results/seed_variability.csv`, `results/temporal_wins_vs_LR.json` | Seed spread on the hold-out, and the number of temporal folds in which each model beats LR. |
| `figures/` | Figures 1–3 of the paper. |

## Licence

The code is released under the MIT licence (see `LICENSE`). The datasets keep their original licences.
