# 🩸 Liver Disease Prediction: a reproducible machine-learning study

[![CI](https://github.com/JOBANPREET20/Liver_Disease_Prediction/actions/workflows/ci.yml/badge.svg)](https://github.com/JOBANPREET20/Liver_Disease_Prediction/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.10%2B-blue)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.7.2-orange)
![License](https://img.shields.io/badge/license-Apache%202.0-green)

> **Abstract.** Predict liver disease from routine liver function blood test results. We study binary classification of **Liver disease** vs **No liver disease** (prevalence 71.2%) on the public *Indian Liver Patient Dataset (ILPD), UCI Machine Learning Repository* dataset
> (n = 570, 10 features). 8 model families — from a dummy baseline and
> logistic regression to gradient-boosted trees (XGBoost, LightGBM, CatBoost)
> and a stacking ensemble — were tuned with Bayesian optimisation (Optuna TPE) and compared with
> 5-fold x 3 repeats cross-validation. The best model by mean CV ROC AUC, **SVM (RBF kernel)**, achieved a held-out
> ROC AUC of **0.819 (95% CI 0.741–0.892)**, PR AUC 0.933 (95% CI 0.891–0.964), sensitivity 0.691 and specificity 0.879 at a decision threshold of 0.73. All results are reported with 95% bootstrap confidence intervals, and predictions are explained
> with SHAP. The most influential features were Albumin (g/dL), Total Proteins (g/dL), Direct Bilirubin (mg/dL), Alkaline Phosphatase (IU/L) and Age.

<p align="center"><img src="reports/figures/cv_model_comparison.png" width="80%"></p>

## Contents

1. [Introduction](#1-introduction)
2. [Data](#2-data)
3. [Methods](#3-methods)
4. [Results](#4-results)
5. [Explainability](#5-explainability)
6. [Limitations and ethical considerations](#6-limitations-and-ethical-considerations)
7. [Reproducing this study](#7-reproducing-this-study)
8. [Interactive app](#8-interactive-app)
9. [Citation](#9-citation)
10. [References](#10-references)

## 1. Introduction

Machine-learning models in clinical diagnosis (hepatology) are often reported with a single accuracy number from a single
train/test split, which hides variance, miscalibration and the gap to simple baselines. This repository applies a
more rigorous protocol, following the TRIPOD reporting guideline (Collins et al., 2015) where applicable:

- every model is compared against a **dummy baseline** and a **linear model**;
- hyper-parameters are tuned **inside** the training data only; the test set is used **once**;
- performance is reported as **mean ± SD over repeated cross-validation** and with **bootstrap confidence intervals**;
- differences between models are tested with the **corrected resampled t-test** (Nadeau & Bengio, 2003);
- the deployed model is **calibrated**, has a principled decision threshold and is **explained with SHAP**;
- a [model card](docs/MODEL_CARD.md) and a [datasheet](docs/DATASHEET.md) document intended use and data provenance.

## 2. Data

| Property | Value |
|---|---|
| Source | [Indian Liver Patient Dataset (ILPD), UCI Machine Learning Repository](https://archive.ics.uci.edu/dataset/225/ilpd+indian+liver+patient+dataset) |
| Population | patients from north-east Andhra Pradesh, India |
| Rows / features | 570 / 10 (9 numeric, 1 categorical) |
| Target | `Liver_Disease` — binary classification of **Liver disease** vs **No liver disease** (prevalence 71.2%) |
| Missing values | 0.1% of feature cells (imputed inside the CV pipeline) |
| Split | stratified 80% train (n = 456) / 20% test (n = 114), seed 42 |

![target distribution](reports/figures/target_distribution.png)

See [`docs/DATASHEET.md`](docs/DATASHEET.md) for collection details and known biases.

## 3. Methods

**Pre-processing.** Median imputation and standardisation for numeric features; most-frequent imputation and
one-hot encoding for categorical features. All steps are fitted inside each CV fold (scikit-learn `Pipeline`) to
avoid information leakage.

**Models.** Dummy baseline, Logistic Regression, SVM (RBF kernel), Random Forest, XGBoost, LightGBM, CatBoost, Stacking Ensemble. The stacking ensemble combines the tuned base learners with a
logistic-regression meta-learner trained on out-of-fold predictions.

**Hyper-parameter optimisation.** Optuna TPE sampler (Akiba et al., 2019), 30 trials per model,
3-fold CV on the training set, objective = ROC AUC.

**Model selection.** 5-fold x 3 repeats stratified cross-validation on the training set; the model with
the best mean ROC AUC is selected and refitted on the full training set.

**Evaluation.**
- Held-out test metrics with 95% percentile bootstrap confidence intervals (1,000 resamples).
- Corrected resampled t-test comparing the selected model with every other model on CV ROC AUC.
- **Calibration.** The selected model's out-of-fold training probabilities are recalibrated with Platt scaling (logistic recalibration), and calibration is reported with the Brier score, expected calibration error (ECE) and reliability diagrams.
- **Decision threshold.** Chosen on out-of-fold training predictions by Youden’s J statistic, never on the test set.
- **Class imbalance.** Class-weighted losses (`class_weight='balanced'` / `scale_pos_weight`) during training; PR AUC and balanced accuracy are reported alongside ROC AUC.
- **Clinical utility.** Decision-curve analysis (net benefit vs. threshold probability; Vickers & Elkin, 2006).
- **Caveats.** Hyper-parameters were tuned on the same training data used for repeated CV, so CV scores are
  mildly optimistic and are used only to rank models; the held-out test set gives the unbiased estimate.
  Percentile bootstrap intervals collapse to a single value when a rate is 0% or 100% on the test set
  (e.g. no false positives); such intervals understate uncertainty. The t-test p-values compare the CV winner on
  the same folds that selected it and are not adjusted for selection or multiple comparisons, so treat them as
  descriptive.

**Explainability.** Model-agnostic SHAP values (Lundberg & Lee, 2017) computed in the original feature space for the
complete deployed pipeline, using a background sample of 50 training rows.

All settings live in [`config.yaml`](config.yaml); the full pipeline is in [`src/train.py`](src/train.py).

## 4. Results

Selected model: **SVM (RBF kernel)** (highest mean CV ROC AUC).

### Cross-validation (5-fold x 3 repeats, training set, n=456)

| Model | ROC AUC | PR AUC | Brier score | Balanced accuracy | Sensitivity (recall) | Specificity | F1 score | Fit time (s) |
|---|---|---|---|---|---|---|---|---|
| **SVM (RBF kernel)** | 0.730 ± 0.046 | 0.884 ± 0.024 | 0.179 ± 0.007 | 0.510 ± 0.022 | 0.989 ± 0.021 | 0.031 ± 0.049 | 0.831 ± 0.010 | 0.04 |
| Random Forest | 0.728 ± 0.045 | 0.880 ± 0.025 | 0.201 ± 0.017 | 0.685 ± 0.055 | 0.619 ± 0.058 | 0.750 ± 0.092 | 0.719 ± 0.047 | 0.35 |
| Stacking Ensemble | 0.723 ± 0.045 | 0.880 ± 0.025 | 0.179 ± 0.009 | 0.540 ± 0.032 | 0.956 ± 0.027 | 0.125 ± 0.070 | 0.828 ± 0.013 | 8.95 |
| LightGBM | 0.723 ± 0.043 | 0.872 ± 0.028 | 0.211 ± 0.012 | 0.684 ± 0.053 | 0.595 ± 0.061 | 0.773 ± 0.084 | 0.704 ± 0.049 | 0.07 |
| XGBoost | 0.722 ± 0.043 | 0.872 ± 0.026 | 0.212 ± 0.013 | 0.683 ± 0.048 | 0.578 ± 0.060 | 0.788 ± 0.073 | 0.694 ± 0.050 | 1.33 |
| Logistic Regression | 0.722 ± 0.048 | 0.880 ± 0.024 | 0.214 ± 0.019 | 0.673 ± 0.059 | 0.560 ± 0.072 | 0.786 ± 0.115 | 0.678 ± 0.057 | 0.14 |
| CatBoost | 0.720 ± 0.042 | 0.879 ± 0.024 | 0.207 ± 0.017 | 0.681 ± 0.055 | 0.619 ± 0.062 | 0.743 ± 0.096 | 0.718 ± 0.047 | 0.11 |
| Dummy baseline | 0.500 ± 0.000 | 0.713 ± 0.003 | 0.205 ± 0.001 | 0.500 ± 0.000 | 1.000 ± 0.000 | 0.000 ± 0.000 | 0.832 ± 0.002 | 0.02 |

### Held-out test set (n=114), 95% bootstrap CI

| Model | ROC AUC | PR AUC | Brier score | Balanced accuracy | Sensitivity (recall) | Specificity | F1 score |
|---|---|---|---|---|---|---|---|
| SVM (RBF kernel) | 0.819 (0.741–0.892) | 0.933 (0.891–0.964) | 0.156 (0.127–0.188) | 0.579 (0.514–0.655) | 0.975 (0.939–1.000) | 0.182 (0.061–0.324) | 0.845 (0.789–0.895) |
| Random Forest | 0.805 (0.715–0.881) | 0.922 (0.873–0.958) | 0.166 (0.136–0.194) | 0.740 (0.647–0.820) | 0.691 (0.593–0.797) | 0.788 (0.630–0.914) | 0.778 (0.701–0.849) |
| Stacking Ensemble | 0.811 (0.730–0.885) | 0.929 (0.884–0.962) | 0.159 (0.130–0.192) | 0.560 (0.492–0.637) | 0.938 (0.882–0.987) | 0.182 (0.062–0.333) | 0.826 (0.762–0.879) |
| LightGBM | 0.790 (0.702–0.870) | 0.914 (0.863–0.954) | 0.188 (0.165–0.209) | 0.746 (0.652–0.826) | 0.704 (0.605–0.808) | 0.788 (0.625–0.919) | 0.786 (0.709–0.855) |
| XGBoost | 0.805 (0.718–0.882) | 0.922 (0.874–0.958) | 0.182 (0.160–0.204) | 0.764 (0.679–0.842) | 0.679 (0.583–0.783) | 0.848 (0.706–0.966) | 0.780 (0.704–0.851) |
| Logistic Regression | 0.802 (0.721–0.875) | 0.927 (0.881–0.959) | 0.176 (0.144–0.207) | 0.764 (0.677–0.844) | 0.679 (0.575–0.785) | 0.848 (0.710–0.964) | 0.780 (0.701–0.852) |
| CatBoost | 0.804 (0.715–0.879) | 0.924 (0.880–0.958) | 0.166 (0.134–0.198) | 0.731 (0.634–0.815) | 0.704 (0.607–0.808) | 0.758 (0.593–0.892) | 0.781 (0.703–0.851) |
| Dummy baseline | 0.500 (0.500–0.500) | 0.711 (0.623–0.789) | 0.206 (0.172–0.243) | 0.500 (0.500–0.500) | 1.000 (1.000–1.000) | 0.000 (0.000–0.000) | 0.831 (0.768–0.882) |
| **Final: calibrated SVM (RBF kernel) @ threshold 0.730** | 0.819 (0.741–0.892) | 0.933 (0.891–0.964) | 0.155 (0.126–0.189) | 0.785 (0.705–0.860) | 0.691 (0.590–0.798) | 0.879 (0.750–0.972) | 0.794 (0.712–0.866) |

### Statistical comparison (corrected resampled t-test on CV ROC AUC)

| Comparison | t | p-value |
|---|---|---|
| SVM (RBF kernel) vs Dummy baseline | 8.94 | <0.0001 |
| SVM (RBF kernel) vs Logistic Regression | 0.62 | 0.5427 |
| SVM (RBF kernel) vs Random Forest | 0.12 | 0.9091 |
| SVM (RBF kernel) vs XGBoost | 0.39 | 0.7039 |
| SVM (RBF kernel) vs LightGBM | 0.38 | 0.7070 |
| SVM (RBF kernel) vs CatBoost | 0.60 | 0.5562 |
| SVM (RBF kernel) vs Stacking Ensemble | 0.63 | 0.5360 |


| | |
|---|---|
| ![roc curves](reports/figures/roc_curves.png) | ![pr curves](reports/figures/pr_curves.png) |
| ![calibration](reports/figures/calibration.png) | ![confusion matrix](reports/figures/confusion_matrix.png) |
| ![decision curve](reports/figures/decision_curve.png) |  |

Machine-readable results: [`reports/metrics.json`](reports/metrics.json), [`reports/cv_results.csv`](reports/cv_results.csv),
[`reports/test_metrics.csv`](reports/test_metrics.csv), [`reports/best_params.json`](reports/best_params.json).

## 5. Explainability

| Global importance (mean \|SHAP\|) | SHAP summary (beeswarm) |
|---|---|
| ![SHAP importance](reports/figures/shap_importance.png) | ![SHAP summary](reports/figures/shap_summary.png) |

The five most important features were **Albumin (g/dL)**, **Total Proteins (g/dL)**, **Direct Bilirubin (mg/dL)**, **Alkaline Phosphatase (IU/L)**, **Age**. SHAP values describe the model's behaviour, not
causal effects. The app shows a per-prediction SHAP waterfall for every input.

## 6. Limitations and ethical considerations

- Labels come from a single hospital region in India and include selection effects (patients vs. non-patients).
- Several liver-function tests are strongly correlated, so per-feature SHAP attributions should be read jointly.
- Moderate discrimination; not suitable as a stand-alone diagnostic test.
- Results come from a single public dataset with internal validation only; **external validation** on an independent cohort has not been performed.
- This is a research and educational project. It is **not a medical device** and must not be used for diagnosis or treatment decisions.

## 7. Reproducing this study

```bash
git clone https://github.com/JOBANPREET20/Liver_Disease_Prediction.git && cd Liver_Disease_Prediction
python -m venv .venv && source .venv/bin/activate
make install     # pip install -r requirements.txt
make train       # full study: tuning, repeated CV, bootstrap CIs, SHAP (~5 min on 2 CPUs)
make test        # unit, data, model and app tests (pytest)
make app         # streamlit run app.py
```

`python -m src.train --fast --output-dir /tmp/run` runs a quick smoke version (used in CI). Results are
deterministic for a fixed `seed` in `config.yaml`. The study was run with Python 3.10.12,
scikit-learn 1.7.2, XGBoost 3.2.0, LightGBM
4.7.0, CatBoost 1.2.10, Optuna 5.1.0 and
SHAP 0.49.1.

```
Liver_Disease_Prediction/
├── app.py                 # Streamlit app (prediction + SHAP, model comparison, dataset, model card)
├── config.yaml            # experiment configuration (features, models, tuning, evaluation)
├── dataset/               # raw public dataset
├── src/
│   ├── data.py            # loading, target mapping, stratified split
│   ├── features.py        # leakage-safe preprocessing pipeline
│   ├── models.py          # model zoo, search spaces, stacking, Platt calibration
│   ├── tuning.py          # Optuna hyper-parameter search
│   ├── evaluation.py      # metrics, repeated CV, bootstrap CIs, corrected t-test, decision curves
│   ├── explain.py         # SHAP in the raw feature space
│   ├── plots.py           # publication-style figures
│   ├── predict.py         # inference API
│   └── train.py           # end-to-end experiment
├── reports/               # generated tables, metrics and figures
├── saved_models/          # final model bundle (joblib)
├── docs/                  # model card, datasheet, references
├── tests/                 # pytest suite
└── .github/workflows/     # continuous integration
```

## 8. Interactive app

`streamlit run app.py` opens an app with five pages: **Prediction** (with a calibrated
probability and a per-prediction SHAP explanation), **Model Comparison**, **Explainability**,
**Dataset** and **Model Card**.

## 9. Citation

If you use this code, please cite it (see also [`CITATION.cff`](CITATION.cff)) and the original dataset:

```bibtex
@software{gill2026liver,
  author = {Gill, Jobanpreet},
  title = {Liver Disease Prediction: a reproducible machine-learning study},
  year = {2026},
  url = {https://github.com/JOBANPREET20/Liver_Disease_Prediction},
  license = {Apache-2.0}
}

@misc{ramana2012ilpd,
  author = {Ramana, Bendi and Venkateswarlu, N.},
  title = {{ILPD (Indian Liver Patient Dataset)}},
  howpublished = {UCI Machine Learning Repository},
  year = {2012},
  doi = {10.24432/C5D02C}
}
```

## 10. References

- Akiba, T., Sano, S., Yanase, T., Ohta, T., & Koyama, M. (2019). Optuna: A next-generation hyperparameter optimization framework. *KDD*.
- Chen, T., & Guestrin, C. (2016). XGBoost: A scalable tree boosting system. *KDD*.
- Collins, G. S., Reitsma, J. B., Altman, D. G., & Moons, K. G. M. (2015). Transparent reporting of a multivariable prediction model for individual prognosis or diagnosis (TRIPOD). *BMJ*, 350, g7594.
- Gebru, T., et al. (2021). Datasheets for datasets. *Communications of the ACM*, 64(12).
- Ke, G., et al. (2017). LightGBM: A highly efficient gradient boosting decision tree. *NeurIPS*.
- Lundberg, S. M., & Lee, S.-I. (2017). A unified approach to interpreting model predictions. *NeurIPS*.
- Mitchell, M., et al. (2019). Model cards for model reporting. *FAT\**.
- Nadeau, C., & Bengio, Y. (2003). Inference for the generalization error. *Machine Learning*, 52(3).
- Platt, J. (1999). Probabilistic outputs for support vector machines. *Advances in Large Margin Classifiers*.
- Prokhorenkova, L., et al. (2018). CatBoost: unbiased boosting with categorical features. *NeurIPS*.
- Vickers, A. J., & Elkin, E. B. (2006). Decision curve analysis. *Medical Decision Making*, 26(6).
- Dataset: see [`docs/references.bib`](docs/references.bib).

## License

Code is released under the [Apache 2.0 License](LICENSE). The dataset is redistributed under its original terms; see the source link above.
