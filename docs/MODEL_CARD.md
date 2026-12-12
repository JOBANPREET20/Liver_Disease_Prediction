# Model Card — Liver Disease Prediction

Following Mitchell et al. (2019), *Model Cards for Model Reporting*.

## Model details
- **Developer:** Jobanpreet Gill ([@JOBANPREET20](https://github.com/JOBANPREET20)), 2026.
- **Model:** calibrated CatBoost, selected from 8 candidates by 5-fold x 3 repeats cross-validated ROC AUC.
- **Hyper-parameters:** tuned with Optuna (30 trials); see `reports/best_params.json`.
- **Output:** calibrated probability of Liver disease and a binary decision at threshold 0.680.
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
- Indian Liver Patient Dataset (ILPD), UCI Machine Learning Repository — n = 583; 466 training / 117 held-out test rows (stratified, seed 42).
- See [DATASHEET.md](DATASHEET.md).

## Quantitative analysis (held-out test set)
| Metric | Value |
|---|---|
| ROC AUC | 0.797 (95% CI 0.718–0.875) |
| PR AUC | 0.919 (95% CI 0.869–0.957) |
| Brier score | 0.163 (95% CI 0.130–0.198) |
| ECE | 0.071 (95% CI 0.054–0.167) |
| Accuracy | 0.726 (95% CI 0.650–0.812) |
| Balanced accuracy | 0.729 (95% CI 0.637–0.820) |
| Sensitivity | 0.723 (95% CI 0.625–0.817) |
| Specificity | 0.735 (95% CI 0.576–0.878) |
| PPV (precision) | 0.870 (95% CI 0.783–0.942) |
| NPV | 0.521 (95% CI 0.395–0.674) |
| F1 | 0.789 (95% CI 0.712–0.857) |
| MCC | 0.423 (95% CI 0.250–0.600) |

## Ethical considerations
- Labels come from a single hospital region in India and include selection effects (patients vs. non-patients).
- Several liver-function tests are strongly correlated, so per-feature SHAP attributions should be read jointly.
- Moderate discrimination; not suitable as a stand-alone diagnostic test.

## Caveats and recommendations
- Internal validation only; validate externally before any real-world use.
- Re-check calibration and the decision threshold when applying to a new population.
- SHAP values explain model behaviour, not causal mechanisms.
