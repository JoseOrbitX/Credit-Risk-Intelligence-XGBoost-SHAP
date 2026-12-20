<div align="center">

# 🏦 Credit Risk Intelligence: End-to-End Loan Default Prediction, Explainable AI & MLOps

**An enterprise-grade Banking & Financial Services (BFSI) machine learning pipeline built on 307,511+ relational borrower records.**

[![Python](https://img.shields.io/badge/Python-3.13-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![XGBoost](https://img.shields.io/badge/XGBoost-Gradient_Boosting-FF6600?style=for-the-badge)](https://xgboost.readthedocs.io/)
[![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-ML_Pipeline-F7931E?style=for-the-badge&logo=scikit-learn&logoColor=white)](https://scikit-learn.org/)
[![SHAP](https://img.shields.io/badge/Explainable_AI-SHAP-E31937?style=for-the-badge)](https://shap.readthedocs.io/)
[![MLflow](https://img.shields.io/badge/MLOps-MLflow_SQLite-0194E2?style=for-the-badge&logo=mlflow&logoColor=white)](https://mlflow.org/)
[![SciPy](https://img.shields.io/badge/Statistics-KS_Test_%26_PSI-8CAAE6?style=for-the-badge)](https://scipy.org/)
[![Domain](https://img.shields.io/badge/Domain-BFSI_%7C_Credit_Risk-0A66C2?style=for-the-badge)]()

*Leak-Free Relational Feature Engineering • Imbalanced Learning • Probability Calibration • Regulatory Explainability • Automated Drift Monitoring*

---

[Business Problem](#-business-problem--financial-impact) •
[Architecture](#-end-to-end-architecture) •
[Dataset & Engineering](#-dataset--relational-feature-engineering) •
[Modeling & Calibration](#-modeling-strategy--probability-calibration) •
[Threshold Optimization](#-business-threshold-optimization) •
[Explainable AI](#-explainable-ai-with-shap-regulatory-compliance) •
[MLOps & Drift](#-mlops-experiment-tracking--data-drift-monitoring) •
[Real-World Scenarios](#-where-this-project-applies-real-world-banking-scenarios) •
[Installation](#-how-to-run-locally) •
[Technical Notes](#️-technical-notes--compatibility-fixes)

</div>

---

## 📌 Executive Summary

In retail banking, digital lending, and fintech, approving a single bad loan can wipe out the profit earned from dozens of good loans—while rejecting creditworthy applicants erodes revenue and customer trust.

**Credit Risk Intelligence** is an end-to-end, production-style loan default prediction system trained on **307,511+ real-world loan applications** aggregated across **3 relational credit tables** from the Home Credit Default Risk dataset. Rather than stopping at a simple Jupyter notebook accuracy score, this project replicates a **real-world bank's Credit Risk & Model Risk Management (MRM) workflow**:

- **Relational Data Engineering:** Aggregates external credit bureau histories and past loan applications onto the primary application table before modeling.
- **Zero Data Leakage:** Performs stratified splitting strictly prior to imputation, scaling, and encoding.
- **Imbalanced Risk Modeling:** Compares an interpretable `LogisticRegression` baseline (`class_weight="balanced"`) against a tuned `XGBClassifier` (`scale_pos_weight`) using 5-Fold Stratified Cross-Validation.
- **Business Decision Optimization:** Translates model probabilities into concrete **Approval Rate vs. Default Recall** policy tables across cutoffs from `0.10` to `0.90`.
- **Probability Calibration:** Applies **Isotonic Regression** to convert weighted risk scores into true, actionable Probabilities of Default (PD).
- **Explainable AI (SHAP):** Provides portfolio-level risk drivers (Beeswarm) and individual borrower rejection explanations (Waterfall) aligned with fair-lending regulations.
- **MLOps & Governance:** Logs every run, parameter, and metric locally in **MLflow** backed by a **SQLite database** (`sqlite:///mlflow.db`).
- **Automated Monitoring:** Tracks feature drift using both the **Kolmogorov-Smirnov (KS) Test** and **Population Stability Index (PSI)** with automated retraining triggers.
- **Artifact Serialization:** Exports portable model artifacts (`JSON`, `PKL`, and `JSON` metadata) ready for API deployment or batch scoring.

---

## 🎯 Business Problem & Financial Impact

When evaluating loan applications, financial institutions face an asymmetric cost matrix:

| Decision | Borrower Repays (`TARGET = 0`) | Borrower Defaults (`TARGET = 1`) |
| :--- | :--- | :--- |
| **Approve Loan** | **True Negative (Profit):** Bank earns interest & fees | **False Negative (Credit Risk):** Bank loses loan principal & recovery costs |
| **Reject Loan** | **False Positive (Opportunity Cost):** Lost interest revenue & customer churn | **True Positive (Risk Avoided):** Bank prevents default loss |

### Why Standard Accuracy Fails
Only **~8%** of borrowers in this dataset default (`TARGET == 1`). A naive model that approves every single applicant achieves **~92% accuracy** while bankrupting the lender's loan portfolio. Therefore, this project evaluates models strictly on:
- **ROC-AUC:** Measures how effectively the model ranks risky borrowers above safe borrowers across all possible thresholds.
- **Recall (Sensitivity):** Measures what percentage of actual defaulters the model successfully catches.
- **Precision:** Measures what percentage of flagged applicants are genuinely high-risk.
- **Approval Rate:** Tracks the percentage of applicants approved under a given risk cutoff to protect business growth.

---

## 🏗️ End-to-End Architecture

```text
┌─────────────────────────────────────────────────────────────────────────┐
│                     1. RELATIONAL DATA INGESTION                        │
│   HC_application_train.csv  │  HC_bureau.csv  │  HC_previous_app.csv    │
└─────────────────────────────┴─────────────────┴─────────────────────────┘
                                     │
                                     ▼ (Aggregate by SK_ID_CURR + Left Join)
┌─────────────────────────────────────────────────────────────────────────┐
│              2. LEAK-FREE PREPROCESSING & FEATURE ENGINEERING           │
│   Fix DAYS_EMPLOYED=365243 anomaly • Age conversion • Outlier capping   │
│   Stratified 80/20 Split → Train-Only Median Imputation → One-Hot Enc.  │
└─────────────────────────────────────────────────────────────────────────┘
                                     │
                                     ▼
┌─────────────────────────────────────────────────────────────────────────┐
│               3. MODELING & IMBALANCE MITIGATION (5-Fold CV)            │
│   Baseline: Logistic Regression (class_weight="balanced")               │
│   Champion: XGBoost Classifier (scale_pos_weight)                       │
└─────────────────────────────────────────────────────────────────────────┘
                                     │
                                     ▼
┌─────────────────────────────────────────────────────────────────────────┐
│              4. CALIBRATION, THRESHOLDING & EXPLAINABILITY              │
│   Cutoff Table (0.10–0.90) • Isotonic Calibration • SHAP Beeswarm/Local │
└─────────────────────────────────────────────────────────────────────────┘
                                     │
                                     ▼
┌─────────────────────────────────────────────────────────────────────────┐
│                5. MLOPS TRACKING, DRIFT & ARTIFACT EXPORT               │
│   MLflow (sqlite:///mlflow.db) • KS-Test & PSI Monitoring • JSON/PKL    │
└─────────────────────────────────────────────────────────────────────────┘
