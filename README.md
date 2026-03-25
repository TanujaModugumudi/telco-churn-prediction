# 📡 Telco Customer Churn Prediction

An end-to-end Machine Learning project that predicts whether a telecom customer is likely to churn, built with LightGBM, SHAP explainability, and deployed as an interactive Streamlit web application.

[![Python](https://img.shields.io/badge/Python-3.11.9-blue?logo=python)](https://www.python.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.32.0-red?logo=streamlit)](https://streamlit.io/)
[![LightGBM](https://img.shields.io/badge/LightGBM-4.3.0-green)](https://lightgbm.readthedocs.io/)
[![SHAP](https://img.shields.io/badge/SHAP-0.45.0-orange)](https://shap.readthedocs.io/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow)](LICENSE)

---



## 📸 App Screenshots

### 🔍 Predict Churn — Input Form
![Predict Page](assets/screenshot_predict.png)

### 📋 Prediction Result with Risk Score
![Prediction Result](assets/screenshot_result.png)

### 📊 Model Insights Dashboard
![Model Insights](assets/screenshot_insights.png)

---

## 📌 Problem Statement

Customer churn is one of the biggest challenges in the telecom industry.  
**Acquiring a new customer costs 5x more than retaining an existing one.**

This project builds a complete ML pipeline to:
- Identify customers at high risk of churning
- Explain *why* each customer is flagged (using SHAP)
- Enable business teams to take proactive retention action

---

## 📂 Dataset

| Property | Details |
|----------|---------|
| Source | [IBM Telco Customer Churn — Kaggle](https://www.kaggle.com/datasets/blastchar/telco-customer-churn) |
| Rows | 7,043 customers |
| Features | 21 (demographics, services, billing) |
| Target | `Churn` — Yes / No |
| Class Ratio | 26.5% Churn · 73.5% No Churn |

---

## 🗂️ Project Structure

```
telco-churn-prediction/
│
├── data/                          # Dataset files (download from Kaggle)
├── notebooks/
│   ├── 01_EDA.ipynb               # Exploratory Data Analysis
│   ├── 02_Model_Building.ipynb    # Model training, SMOTE, tuning
│   └── 03_SHAP_Explainability.ipynb  # SHAP analysis
├── models/
│   ├── best_model.pkl             # Trained LightGBM model
│   ├── scaler.pkl                 # StandardScaler
│   ├── best_threshold.pkl         # Optimal decision threshold
│   ├── feature_names.pkl          # Feature column order
│   └── shap_explainer.pkl         # SHAP TreeExplainer
├── app/
│   └── app.py                     # Streamlit application
├── assets/                        # Screenshots for README
├── requirements.txt
└── README.md
```

---

## 🔄 Project Pipeline

```
Raw Data
   ↓
Exploratory Data Analysis (EDA)
   ↓
Data Preprocessing + Feature Engineering
   ↓
Train / Test Split (Stratified 80/20)
   ↓
SMOTE — Handle Class Imbalance (Train only)
   ↓
Train 4 Models → Compare Before & After SMOTE
   ↓
Hyperparameter Tuning (RandomizedSearchCV)
   ↓
Threshold Tuning (Precision-Recall Curve)
   ↓
SHAP Explainability (Global + Per Customer)
   ↓
Streamlit App → Deploy on Streamlit Cloud
```

---

## 🧪 Models Trained & Compared

| Model | Recall (Before SMOTE) | Recall (After SMOTE) |
|-------|----------------------|----------------------|
| Logistic Regression | 52.41% | 54.28% |
| Random Forest | 45.45% | 49.47% |
| XGBoost | 54.01% | 55.61% |
| **LightGBM** | **55.88%** | **56.42%** |

> SMOTE consistently improved Recall across all models — confirming that handling class imbalance helps the model better identify actual churners.

---

## 🏆 Final Model Performance — LightGBM

After **RandomizedSearchCV** (50 iterations, 9 hyperparameters) and **threshold tuning** (0.50 → 0.43):

| Metric | Score |
|--------|-------|
| Accuracy | 74.48% |
| Precision | 51.30% |
| **Recall** | **78.88%** |
| F1 Score | 62.17% |
| ROC-AUC | 82.80% |

> **Why Recall matters most here:** Missing a churner (False Negative) is far more costly than a false alarm (False Positive). The threshold was lowered from 0.50 → 0.43 to prioritize catching churners.

---

## 🧠 SHAP Explainability

SHAP (SHapley Additive exPlanations) reveals *why* the model makes each prediction.

**Top finding:** `Contract_Month-to-month` is the single strongest churn driver.  
Customers on month-to-month contracts have **zero switching cost** and churn at 3x the rate of two-year contract customers.

**SHAP outputs in this project:**
- Global feature importance (bar plot)
- Beeswarm summary plot (direction + magnitude of impact)
- Dependence plot (top feature deep dive)
- Per-customer waterfall plot (in the Streamlit app)

---

## 🚀 Run Locally

### 1. Clone the repository
```bash
git clone https://github.com/yourusername/telco-churn-prediction.git
cd telco-churn-prediction
```

### 2. Create and activate virtual environment
```bash
python -m venv venv
venv\Scripts\activate        # Windows
source venv/bin/activate     # Mac/Linux
```

### 3. Install dependencies
```bash
pip install -r requirements.txt
```

### 4. Download the dataset
Download from [Kaggle](https://www.kaggle.com/datasets/blastchar/telco-customer-churn) and place `WA_Fn-UseC_-Telco-Customer-Churn.csv` in the `data/` folder.

### 5. Run the notebooks in order
```
notebooks/01_EDA.ipynb
notebooks/02_Model_Building.ipynb
notebooks/03_SHAP_Explainability.ipynb
```

### 6. Launch the Streamlit app
```bash
cd app
streamlit run app.py
```

---

## 🛠️ Tech Stack

| Category | Tools |
|----------|-------|
| Language | Python 3.11.9 |
| ML Models | LightGBM, XGBoost, Random Forest, Logistic Regression |
| Imbalance Handling | imbalanced-learn (SMOTE) |
| Explainability | SHAP |
| Data | Pandas, NumPy |
| Visualization | Matplotlib, Seaborn |
| App | Streamlit |
| Model Persistence | Joblib |

---


## 👤 Author

**Tanuja Modugumudi**  

📧 tanujamodugumudi@gmail.com