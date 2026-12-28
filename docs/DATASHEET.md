# Datasheet — Indian Liver Patient Dataset (ILPD), UCI Machine Learning Repository

Following Gebru et al. (2021), *Datasheets for Datasets*. Facts are from the public source; this repository did not collect any data.

## Motivation
- **Purpose:** public benchmark for clinical diagnosis (hepatology).
- **Source:** [https://archive.ics.uci.edu/dataset/225/ilpd+indian+liver+patient+dataset](https://archive.ics.uci.edu/dataset/225/ilpd+indian+liver+patient+dataset).

## Composition
- **Instances:** 583 rows; each row is one patient.
- **Target:** `Liver_Disease` — 71.2% positive (Liver disease).
- **Population:** patients from north-east Andhra Pradesh, India.
- **Missing data:** 0.1% of feature cells overall.

| Column | Description | Type | Missing |
|---|---|---|---|
| `Age` | Age | numeric | 0.0% |
| `Gender` | Gender | categorical | 0.0% |
| `Total_Bilirubin` | Total Bilirubin (mg/dL) | numeric | 0.0% |
| `Direct_Bilirubin` | Direct Bilirubin (mg/dL) | numeric | 0.0% |
| `Alkaline_Phosphotase` | Alkaline Phosphatase (IU/L) | numeric | 0.0% |
| `Alamine_Aminotransferase` | Alanine Aminotransferase / ALT (IU/L) | numeric | 0.0% |
| `Aspartate_Aminotransferase` | Aspartate Aminotransferase / AST (IU/L) | numeric | 0.0% |
| `Total_Proteins` | Total Proteins (g/dL) | numeric | 0.0% |
| `Albumin` | Albumin (g/dL) | numeric | 0.0% |
| `Albumin_and_Globulin_Ratio` | Albumin / Globulin Ratio | numeric | 0.7% |

## Collection process
See the original source and citation. Collection protocol, consent and sampling are as documented by the dataset authors.

## Preprocessing in this repository
- rows with missing target and exact duplicate records dropped (so duplicates cannot straddle train/test or CV folds).
- Imputation, scaling and encoding happen inside the model pipeline (see `src/features.py`); the raw CSV in `dataset/` is unchanged.

## Uses and known limitations
- Labels come from a single hospital region in India and include selection effects (patients vs. non-patients).
- Several liver-function tests are strongly correlated, so per-feature SHAP attributions should be read jointly.
- Moderate discrimination; not suitable as a stand-alone diagnostic test.

## Distribution and maintenance
Redistributed here for reproducibility under the source's terms. Please cite the original authors:

```bibtex
@misc{ramana2012ilpd,
  author = {Ramana, Bendi and Venkateswarlu, N.},
  title = {{ILPD (Indian Liver Patient Dataset)}},
  howpublished = {UCI Machine Learning Repository},
  year = {2012},
  doi = {10.24432/C5D02C}
}
```
