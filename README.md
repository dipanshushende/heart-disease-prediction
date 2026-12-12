# ❤️ Heart Disease Prediction — ML Classification Pipeline & Dashboard

An end-to-end Machine Learning web application built with **Python**, **Scikit-Learn**, and **Flask** that predicts the likelihood of heart disease from clinical patient metrics using the **UCI Heart Disease Dataset**.

---

## 🚀 Key Features

- **Automated Data Cleaning & Imputation:** Handles missing clinical values and replaces physiologically invalid zero entries in resting blood pressure (`trestbps`) and serum cholesterol (`chol`) with median imputation.
- **Feature Engineering & Scaling:** Applies one-hot encoding for categorical clinical indicators (`cp`, `restecg`, `slope`, `thal`) and `StandardScaler` normalization prior to model training.
- **Comparative Model Evaluation:** Trains and evaluates **Logistic Regression** and **Decision Tree (`max_depth=5`)** classifiers on an 80/20 stratified train-test split.
- **Visual Diagnostics:** Generates side-by-side **Confusion Matrices** and **ROC-AUC Curves** directly inside the dashboard and saves high-resolution plots to `plots/`.
- **Interactive Risk Predictor:** Live web form allowing users to input patient parameters and compare predicted risk probabilities between models.

---

## 📊 Model Performance Comparison

| Algorithm | Accuracy | Precision | Recall | F1-Score | ROC-AUC |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Logistic Regression** | **80.98%** | **81.90%** | 84.31% | **83.09%** | **0.8888** |
| **Decision Tree (`max_depth=5`)** | 78.80% | 77.39% | **87.25%** | 82.03% | 0.8379 |

- **Logistic Regression** achieves the highest overall discrimination (**0.8888 ROC-AUC**) and balanced precision/accuracy.
- **Decision Tree** delivers higher sensitivity (**87.25% Recall**), minimizing false negatives in clinical screening scenarios.

---

## 🗂️ Project Structure

```text
heart-disease-prediction/
├── app.py                   # Flask server, ML pipeline, visualization generator & UI
├── heart_disease_uci.csv    # UCI Heart Disease clinical dataset (920 patient records)
├── plots/                   # Auto-generated evaluation charts
│   ├── confusion_matrix.png
│   └── roc_curve.png
├── requirements.txt         # Python dependencies
├── .gitignore
└── README.md
