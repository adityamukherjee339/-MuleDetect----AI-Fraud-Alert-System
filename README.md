# MuleDetect — AI Fraud Alert System

An AI/ML system to classify bank accounts as **Mule (Fraud)** or **Legitimate** using XGBoost and SHAP explainability.

## Features
- XGBoost classifier with `scale_pos_weight` for extreme class imbalance (0.89% fraud)
- Median imputation + RobustScaler preprocessing pipeline
- SHAP TreeExplainer for per-prediction explainability
- Streamlit dashboard with real-time fraud risk verdict

## How to Run

```bash
pip install -r requirements.txt
python train_model.py
python -m streamlit run app.py
```

## Project Structure

```
MuleDetect/
├── app.py            # Streamlit dashboard
├── train_model.py    # ML training pipeline
├── requirements.txt  # Dependencies
└── README.md
```

## Model Performance (on real dataset — 9,082 accounts, 0.89% fraud)
- **ROC-AUC:** 0.93
- **PR-AUC:** 0.35
- **Fraud Recall:** 31–44%
