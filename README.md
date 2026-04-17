# Heart Disease Prediction using Machine Learning

## Overview
This project predicts the presence and severity of heart disease using machine learning techniques.  
The problem is formulated as a **multi-class classification task**, where the model predicts disease severity levels from 0 to 4.

## Dataset
Dataset used: Heart Disease UCI Dataset  
Source: https://www.kaggle.com/datasets/redwankarimsony/heart-disease-data

## Target Variable
- `num`
    - 0 → No disease
    - 1 → Mild
    - 2 → Moderate
    - 3 → Severe
    - 4 → Very Severe

## Features
Key features used in the model:
- age
- sex
- chest pain type (cp)
- resting blood pressure (trestbps)
- cholesterol (chol)
- fasting blood sugar (fbs)
- resting ECG (restecg)
- max heart rate (thalch)
- exercise induced angina (exang)
- oldpeak
- slope
- number of vessels (ca)
- thalassemia (thal)

## Data Preprocessing
- Removed unnecessary columns (`id`)
- Handled missing values using mean imputation
- Applied One-Hot Encoding for categorical variables
- Feature scaling using StandardScaler
- Train-test split (80/20)

## Models Used
The following models were trained and compared:

- Logistic Regression (max_iter=1000)
- Support Vector Machine (SVM)
- Random Forest (n_estimators=100)
- XGBoost (eval_metric='logloss')

## Evaluation Metrics
Models were evaluated using:
- Accuracy
- Precision (weighted)
- Recall (weighted)
- F1-score (weighted)

## Results

| Model | Accuracy | Precision | Recall | F1-score |
|------|----------|-----------|--------|----------|
| XGBoost | 0.6467 | 0.6425 | 0.6467 | 0.6443 |
| Random Forest | 0.6467 | 0.6021 | 0.6467 | 0.6206 |
| Logistic Regression | 0.5815 | 0.6429 | 0.5815 | 0.6047 |
| SVM | 0.5435 | 0.6285 | 0.5435 | 0.5757 |

## Best Model
🏆 **XGBoost achieved the best performance** with highest F1-score and accuracy.

## Outputs Saved
The project generates and saves:
- Classification reports (CSV)
- Confusion matrices (images)
- Model comparison results (CSV + plot)
- Predictions for each model
