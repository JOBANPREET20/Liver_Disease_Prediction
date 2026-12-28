# Model Card — Liver Disease Prediction

Following Mitchell et al. (2019), *Model Cards for Model Reporting*.

## Model details
- **Developer:** Jobanpreet Gill ([@JOBANPREET20](https://github.com/JOBANPREET20)), 2026.
- **Model:** calibrated SVM (RBF kernel), selected from 8 candidates by 5-fold x 3 repeats cross-validated ROC AUC.
- **Hyper-parameters:** tuned with Optuna (30 trials); see `reports/best_params.json`.
- **Output:** calibrated probability of Liver disease and a binary decision at threshold 0.730.
- **License:** Apache 2.0.

## Intended use
- **Primary use:** education, research and demonstration of a rigorous ML workflow in clinical diagnosis (hepatology).
- **Out of scope:** clinical diagnosis, triage or treatment decisions; use on populations unlike the training data.

## Factors
- Training population: patients from north-east Andhra Pradesh, India.
- Performance has not been audited across demographic subgroups; subgroup sample sizes are small.

## Metrics
ROC AUC (discrimination), PR AUC (positive-class focus), Brier score and ECE (calibration), sensitivity, specificity, PPV, NPV, F1 and MCC at the chosen threshold. Uncertainty is quantified with 95% bootstrap confidence intervals.

## Training and evaluation data
- Indian Liver Patient Dataset (ILPD), UCI Machine Learning Repository — n = 570; 456 training / 114 held-out test rows (stratified, seed 42).
- See [DATASHEET.md](DATASHEET.md).

## Quantitative analysis (held-out test set)
| Metric | Value |
|---|---|
| ROC AUC | 0.819 (95% CI 0.741–0.892) |
| PR AUC | 0.933 (95% CI 0.891–0.964) |
| Brier score | 0.155 (95% CI 0.126–0.189) |
| ECE | 0.092 (95% CI 0.059–0.170) |
| Accuracy | 0.746 (95% CI 0.667–0.825) |
| Balanced accuracy | 0.785 (95% CI 0.705–0.860) |
| Sensitivity | 0.691 (95% CI 0.590–0.798) |
| Specificity | 0.879 (95% CI 0.750–0.972) |
| PPV (precision) | 0.933 (95% CI 0.862–0.985) |
| NPV | 0.537 (95% CI 0.409–0.674) |
| F1 | 0.794 (95% CI 0.712–0.866) |
| MCC | 0.518 (95% CI 0.360–0.662) |

## Ethical considerations
- Labels come from a single hospital region in India and include selection effects (patients vs. non-patients).
- Several liver-function tests are strongly correlated, so per-feature SHAP attributions should be read jointly.
- Moderate discrimination; not suitable as a stand-alone diagnostic test.

## Caveats and recommendations
- Internal validation only; validate externally before any real-world use.
- Re-check calibration and the decision threshold when applying to a new population.
- SHAP values explain model behaviour, not causal mechanisms.
