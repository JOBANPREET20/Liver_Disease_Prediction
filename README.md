# 🩸 Liver Disease Prediction

Predict liver disease from routine liver function blood test results. Built with **Streamlit** and **scikit-learn**.

## Features

- Interactive prediction form with sensible default values
- Prediction with probability score
- Insights page: model metrics, feature importance, target distribution, correlation heatmap and dataset explorer
- Single scikit-learn `Pipeline` (imputation, scaling, one-hot encoding and model) saved as one pickle file

## Project Structure

```
Liver_Disease_Prediction/
│
├── app.py                 # Streamlit web application
├── train_model.py         # Trains the model and saves it to saved_models/
├── requirements.txt       # Python dependencies
├── dataset/
│   └── liver_patient.csv   # Dataset
├── saved_models/
│   ├── model.pkl          # Trained pipeline
│   └── metrics.json       # Test metrics and feature importance
└── README.md
```

## Setup and Installation

1. **Clone the repository**
   ```
   git clone https://github.com/JOBANPREET20/Liver_Disease_Prediction.git
   cd Liver_Disease_Prediction
   ```

2. **Create and activate a virtual environment**
   ```
   python -m venv .venv
   .\.venv\Scripts\activate     # Windows
   source .venv/bin/activate    # Linux/Mac
   ```

3. **Install required packages**
   ```
   pip install -r requirements.txt
   ```

4. **(Optional) Retrain the model**
   ```
   python train_model.py
   ```

5. **Run the application**
   ```
   streamlit run app.py
   ```

## Inputs

- Age
- Gender
- Total Bilirubin (mg/dL)
- Direct Bilirubin (mg/dL)
- Alkaline Phosphatase (IU/L)
- Alanine Aminotransferase / ALT (IU/L)
- Aspartate Aminotransferase / AST (IU/L)
- Total Proteins (g/dL)
- Albumin (g/dL)
- Albumin / Globulin Ratio

## Model

- **Task:** Binary classification of `Liver_Disease`
- **Algorithm:** Random Forest Classifier
- **Train/test split:** 80/20 (466 / 117 rows)
- **Most important features:** Total Bilirubin (mg/dL), Direct Bilirubin (mg/dL), Alkaline Phosphatase (IU/L), Alanine Aminotransferase / ALT (IU/L), Aspartate Aminotransferase / AST (IU/L)

| Metric | Test score |
|---|---|
| Accuracy | 0.7607 |
| Precision | 0.8161 |
| Recall | 0.8554 |
| F1 Score | 0.8353 |
| ROC AUC | 0.8164 |

## Dataset

[Indian Liver Patient Dataset (ILPD), UCI Machine Learning Repository](https://archive.ics.uci.edu/dataset/225/ilpd+indian+liver+patient+dataset) — 583 rows, 11 columns.

## Disclaimer

This project is for educational purposes only and must not be used as medical advice.

## Acknowledgements

- Dataset: Indian Liver Patient Dataset (ILPD), UCI Machine Learning Repository
- Streamlit for the interactive web interface
- Scikit-learn for machine learning models
