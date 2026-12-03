# Home Credit Default Risk: GCI Global 2026 In-class Competition

In-class competition from the University of Tokyo GCI course (2026).

**Public leaderboard AUC: 0.765**
Local 5-fold CV AUC: 0.7614 (mean of 5 folds).

Task: predict the probability that a Home Credit customer defaults (`TARGET = 1`). Metric: ROC-AUC, so the submission holds probabilities, not labels.

## Final model
A weighted average of three gradient-boosting models: XGBoost (0.365), LightGBM (0.338) and CatBoost (0.297). Weights were learned on out-of-fold predictions. Each model is trained on all training data with 3 seeds.

| Model | CV AUC (mean of 5 folds) |
|---|---|
| Weighted ensemble (final) | 0.7614 |
| XGBoost | 0.7601 |
| LightGBM | 0.7596 |
| CatBoost | 0.7593 |
| Equal average (includes AdaBoost) | 0.7589 |
| AdaBoost | 0.7381 |

The weights were tuned on the same out-of-fold predictions, so the ensemble score is slightly optimistic.

## What I did
1. EDA: class imbalance, missing values, odd values (`365243`, `XNA`).
2. Features a lender would care about: payment/income ratio, loan term, mean of the outside scores. These added +0.0073 AUC, better in 5 of 5 folds.
3. Experiment log: one change at a time on the same folds. Changes that were better in only 3 of 5 folds were treated as noise and dropped.
4. Leakage checks, a model comparison, and the ensemble.
5. Optuna tuning (`notebooks/02`): small gains in a side test, but no gain once copied into the full pipeline, so the submitted model keeps the hand-set parameters.

## Rules followed
Only `train.csv` and `test.csv` were used. No external data, no hand-labeling, fixed seeds.

## Repo layout
```
notebooks/01_competition_solution_final.ipynb   the final solution
notebooks/02_optuna_tuning_experiment.ipynb     tuning experiment, not used in the submission
submissions/submission.csv                      the submitted predictions (61,500 rows)
data/README.md                                  where the data comes from
requirements.txt
```

## Notes
- In notebook 01, Section 6 writes a first two-model blend and Section 6b overwrites `submission.csv` with the final three-model ensemble. The output printed in Section 6 refers to the first blend.
- *Run all* takes about 1.5 hours (the AdaBoost comparison in Section 5c is about 35 minutes of that).

## Run it
Put the competition files in `input/` (see `data/README.md`), install `requirements.txt`, and run notebook 01 top to bottom. It was developed in Google Colab.
