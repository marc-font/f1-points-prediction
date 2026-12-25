# Predicting Formula 1 Points Finishes (2010–2024)

Machine learning project that predicts whether a Formula 1 driver finishes in the points (Top 10) using only information available **before the race**. Developed for *Fundamentals of Machine Learning* at the Universitat Autònoma de Barcelona (UAB), 2026–27.

**Authors:** Marc Font Hostalet, David Redrejo Pérez and Elias Barreiro Pena (Project Team 05).

## Headline results

Evaluated once on a strictly chronological held-out test set (2022–2024, the ground-effect era, 1,359 entries), against the naive `grid <= 10` baseline (77.12% accuracy, 0.8316 ROC-AUC):

| Model | Test accuracy | Test ROC-AUC | Notes |
| --- | --- | --- | --- |
| Linear SVM (hinge loss, C = 0.001) | **80.13%** (+3.02 pp) | 0.8722 | Best accuracy; margin-based ranking |
| L1 Logistic Regression (C = 0.01) | 79.84% (+2.72 pp) | **0.8728** | Best ROC-AUC; drops all 7 circuit-history features |
| L2 Logistic Regression (C = 0.005) | 79.84% (+2.72 pp) | 0.8719 | Best calibration (log-loss 0.4533, Brier 0.1437) |

A 7-subset ablation over the three feature groups shows that **qualifying context + rolling form capture virtually all the pre-race signal**: adding historical circuit characteristics changes ROC-AUC by at most +0.0006. Error analysis also shows most remaining false positives are race-day retirements, which no pre-race model can foresee.

## Approach

- **Data:** Ergast / Kaggle Formula 1 relational database, restricted to the unified Top-10 points era (2010–2024): 305 Grands Prix, 6,436 driver-race entries, 47.4% positive rate.
- **Features:** 26 strictly pre-race features in three disjoint groups — **A** qualifying & grid context (8), **B** rolling constructor/driver momentum (11), **C** historical circuit characteristics (7) — built with race-level `shift(1)` history and verified by adversarial leakage tests (future- and same-race mutation, max difference 0.0).
- **Validation:** strict chronological splits — train 2010–2016, validation 2017–2021 for hyperparameter tuning, refit on 2010–2021, single evaluation on 2022–2024.
- **Models:** interpretable regularized linear families only — L1/L2 logistic regression and linear SVM — compared through ablation, leave-one-group-out analysis and coefficient inspection.

## Repository structure

```
notebooks/
  01_followup1_obtain_scrub_explore.ipynb   # data audit, scrubbing, feature engineering, EDA
  02_followup2_model_interpret.ipynb        # tuning, benchmarking, ablation, interpretation
src/                                        # data loading and leakage-free feature pipeline
tests/                                      # pipeline unit tests (pytest)
data/processed/                             # modeling dataset produced by notebook 01
reports/final_report.pdf                    # full project report
requirements.txt
```

## How to run

```bash
pip install -r requirements.txt
jupyter notebook
```

Run the notebooks in order. Notebook 02 works directly from the included `data/processed/f1_modeling_2010_2024.csv`. To rerun notebook 01 from scratch, download the [Formula 1 World Championship dataset on Kaggle](https://www.kaggle.com/datasets/rohanrao/formula-1-world-championship-1950-2020) and place its CSV tables in `data/raw/` (the raw tables are not redistributed here).

Run the tests with:

```bash
pytest
```

## Tech stack

Python · pandas · NumPy · scikit-learn · SciPy · statsmodels · matplotlib · seaborn · Jupyter
