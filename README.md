 <div align="center">

# 🏦 CREDIT RISK INTELLIGENCE

### AI-POWERED LOAN REPAYMENT DIFFICULTY PREDICTION

**END-TO-END MACHINE LEARNING · EXPLAINABLE AI · MLOPS · BFSI ANALYTICS**

<br>

<img src="https://img.shields.io/badge/PYTHON-3.13-3776AB?style=for-the-badge&logo=python&logoColor=white" />
<img src="https://img.shields.io/badge/XGBOOST-GRADIENT_BOOSTING-FF6600?style=for-the-badge&logo=xgboost&logoColor=white" />
<img src="https://img.shields.io/badge/SCIKIT--LEARN-ML_PIPELINE-F7931E?style=for-the-badge&logo=scikitlearn&logoColor=white" />
<img src="https://img.shields.io/badge/SHAP-EXPLAINABLE_AI-9B59B6?style=for-the-badge" />
<img src="https://img.shields.io/badge/MLFLOW-MLOPS-0194E2?style=for-the-badge&logo=mlflow&logoColor=white" />

<img src="https://img.shields.io/badge/DOMAIN-BANKING_&_BFSI-10213B?style=for-the-badge" />
<img src="https://img.shields.io/badge/FOCUS-CREDIT_RISK-087E8B?style=for-the-badge" />
<img src="https://img.shields.io/badge/PROJECT-DATA_SCIENCE-D9A441?style=for-the-badge" />

<br><br>

### Turning Financial Data Into Intelligent Risk Insights

*An end-to-end credit-risk analytics project using borrower application data, relational financial information, machine learning, probability calibration and explainable AI.*

<br>

**307,511+**  
Borrower application records in the main training dataset

**5-FOLD**  
Stratified cross-validation strategy

**0.10–0.90**  
Illustrative risk-threshold exploration range

<br>

</div>

---

<div align="center">

## 🌐 PROJECT NAVIGATION

[Overview](#-executive-summary) · [Business Problem](#-business-problem--financial-impact) · [Architecture](#-end-to-end-architecture) · [Data Engineering](#-dataset--relational-feature-engineering) · [Machine Learning](#-modeling-strategy) · [Calibration](#-probability-calibration) · [SHAP](#-explainable-ai--shap) · [MLOps](#-mlops--model-monitoring) · [Installation](#-how-to-run-locally) · [Author](#-about-the-author)

</div>

---

# 🌟 EXECUTIVE SUMMARY

<div align="center">

### A Banking Analytics & Machine Learning Portfolio Project

</div>

In retail banking, digital lending and financial services, assessing repayment risk is an important part of responsible credit decision-making.

**Credit Risk Intelligence** explores how machine learning can identify patterns associated with borrower repayment difficulties using the Home Credit Default Risk dataset.

The project is designed around a banking-oriented analytical workflow, moving beyond a simple model prediction towards data preparation, model evaluation, business threshold analysis, explainability and model monitoring.

### 💎 Core Project Capabilities

<table>
<tr>
<td width="50%" valign="top">

### 🔵 01. Relational Data Engineering

- Borrower-level data integration.
- Historical credit information.
- Previous application analysis.
- Financial feature aggregation.

</td>
<td width="50%" valign="top">

### 🟢 02. Leakage-Aware Processing

- Stratified train-validation splitting.
- Training-only imputation.
- Numerical scaling.
- Categorical encoding.

</td>
</tr>
<tr>
<td width="50%" valign="top">

### 🟠 03. Imbalanced Risk Modelling

- Logistic Regression baseline.
- XGBoost classification.
- Class imbalance handling.
- Stratified cross-validation.

</td>
<td width="50%" valign="top">

### 🟣 04. Explainable AI

- SHAP feature importance.
- Portfolio-level explanations.
- Individual prediction explanations.
- Risk factor interpretation.

</td>
</tr>
<tr>
<td width="50%" valign="top">

### 🔴 05. Business Decision Analysis

- Risk probability analysis.
- Threshold comparison.
- Precision and recall trade-offs.
- Approval-rate analysis.

</td>
<td width="50%" valign="top">

### ⚫ 06. MLOps & Monitoring

- MLflow experiment tracking.
- SQLite metadata storage.
- Model artifact management.
- KS and PSI monitoring concepts.

</td>
</tr>
</table>

---

# 🎯 BUSINESS PROBLEM & FINANCIAL IMPACT

Financial institutions face an important challenge when assessing loan applications:

**How can a bank identify borrowers with higher repayment risk without unnecessarily rejecting creditworthy customers?**

The project focuses on understanding two types of prediction errors.

### 💰 Credit-Risk Decision Matrix

<table>
<tr>
<th align="center" bgcolor="#10213B"><font color="white">LENDING DECISION</font></th>
<th align="center" bgcolor="#087E8B"><font color="white">BORROWER REPAYS</font></th>
<th align="center" bgcolor="#C94C4C"><font color="white">REPAYMENT DIFFICULTIES</font></th>
</tr>
<tr>
<td><b>Approve Loan</b></td>
<td>🟢 <b>True Negative</b><br>Correctly identified lower-risk borrower.</td>
<td>🔴 <b>False Negative</b><br>Higher-risk borrower incorrectly approved.</td>
</tr>
<tr>
<td><b>Reject Loan</b></td>
<td>🟠 <b>False Positive</b><br>Potentially creditworthy borrower rejected.</td>
<td>🟢 <b>True Positive</b><br>Higher-risk borrower correctly identified.</td>
</tr>
</table>

### ⚠️ Why Standard Accuracy Is Not Enough

The Home Credit dataset has an imbalanced target distribution, with the positive class representing a relatively small share of applications.

A model that predicts only the majority class may achieve apparently high accuracy while failing to identify borrowers with repayment difficulties.

Therefore, this project emphasises:

| Metric | Financial Interpretation |
|---|---|
| ROC-AUC | Ability to rank higher-risk borrowers above lower-risk borrowers |
| Recall | Percentage of actual positive cases identified |
| Precision | Percentage of predicted positive cases that are actually positive |
| PR-AUC | Precision-recall performance for the minority class |
| F1-Score | Balance between precision and recall |
| Approval Rate | Percentage of applicants that would pass a selected illustrative threshold |

---

# 🏗️ END-TO-END ARCHITECTURE

<div align="center">

### The Credit Risk Intelligence Pipeline

</div>

```mermaid
flowchart TD
    A["📂 DATA INGESTION<br/>Home Credit Dataset"] 
    B["🔗 RELATIONAL DATA ENGINEERING<br/>Borrower-Level Aggregation"]
    C["🔍 EXPLORATORY DATA ANALYSIS<br/>Data Quality & Risk Patterns"]
    D["⚙️ FEATURE ENGINEERING<br/>Financial Risk Indicators"]
    E["🧹 PREPROCESSING<br/>Stratified Split & Transformation"]
    F["🤖 MACHINE LEARNING<br/>Logistic Regression & XGBoost"]
    G["📊 MODEL EVALUATION<br/>ROC-AUC, PR-AUC, Recall"]
    H["🎯 THRESHOLD ANALYSIS<br/>Risk & Approval Trade-Off"]
    I["🧪 PROBABILITY CALIBRATION<br/>Isotonic Regression"]
    J["🔍 EXPLAINABLE AI<br/>SHAP"]
    K["📦 MLOPS & MONITORING<br/>MLflow, KS & PSI"]
    
    A --> B --> C --> D --> E --> F --> G --> H --> I --> J --> K

    style A fill:#10213B,color:#FFFFFF
    style B fill:#087E8B,color:#FFFFFF
    style C fill:#087E8B,color:#FFFFFF
    style D fill:#D9A441,color:#10213B
    style E fill:#10213B,color:#FFFFFF
    style F fill:#087E8B,color:#FFFFFF
    style G fill:#D9A441,color:#10213B
    style H fill:#9B59B6,color:#FFFFFF
    style I fill:#9B59B6,color:#FFFFFF
    style J fill:#087E8B,color:#FFFFFF
    style K fill:#10213B,color:#FFFFFF
```

---

# 📁 DATASET & RELATIONAL FEATURE ENGINEERING

The project uses the publicly available **Home Credit Default Risk** dataset.

### 📊 Primary Dataset

| Dataset | Description |
|---|---|
| `HC_application_train.csv` | Main borrower application and target information |
| `HC_application_test.csv` | Test application records |
| `HC_previous_application.csv` | Previous loan application history |
| `HC_bureau.csv` | External credit bureau information |
| `HC_bureau_balance.csv` | Historical bureau credit balances |
| `HC_installments_payments.csv` | Historical installment payments |
| `HC_credit_card_balance.csv` | Credit card balance information |
| `HC_POS_CASH_balance.csv` | Point-of-sale and cash loan information |
| `HC_sample_submission.csv` | Sample prediction submission |
| `HomeCredit_columns_description.csv` | Dataset column definitions |

### 🔗 Relational Data Engineering

The borrower identifier `SK_ID_CURR` provides the basis for integrating application-level and historical financial information.

The intended aggregation workflow includes:

1. Identify the relevant borrower-level key.
2. Aggregate historical records at the borrower level.
3. Create meaningful financial and behavioural indicators.
4. Join aggregated features to the main application dataset.
5. Validate row counts, missing values and duplicate keys.

### 💡 Example Relational Feature Ideas

| Data Source | Potential Feature |
|---|---|
| Credit Bureau | Number of active credit accounts |
| Previous Applications | Previous application approval patterns |
| Installment Payments | Late payment frequency |
| Credit Card Balance | Credit utilisation trends |
| POS/CASH Balance | Historical loan status patterns |

*Relational feature aggregation should be marked as completed only for the datasets actually processed and validated in the notebook.*

---

# ⚙️ FINANCIAL FEATURE ENGINEERING

Feature engineering translates raw application information into meaningful borrower-level indicators.

| Engineered Feature | Interpretation |
|---|---|
| `AGE_YEARS` | Borrower age in years |
| `EMPLOYMENT_YEARS` | Employment duration in years |
| `EMPLOYMENT_STATUS_UNKNOWN` | Missing or special employment-duration indicator |
| `CREDIT_TO_INCOME_RATIO` | Credit amount relative to income |
| `ANNUITY_TO_INCOME_RATIO` | Annuity relative to income |
| `CREDIT_TO_GOODS_RATIO` | Credit relative to goods price |
| `INCOME_PER_FAMILY_MEMBER` | Income relative to family size |
| `CHILDREN_TO_FAMILY_RATIO` | Children relative to family size |
| `EXT_SOURCE_MEAN` | Average available external source scores |
| `EXT_SOURCE_STD` | Variation across external source scores |

### 🔍 Special Data Treatment

The `DAYS_EMPLOYED` variable contains a special sentinel value (`365243`) in the Home Credit dataset.

This requires careful treatment before calculating employment duration.

The preprocessing workflow also considers:

- Missing values.
- Infinite ratio values.
- Division by zero.
- Numerical scaling.
- Categorical encoding.
- Feature consistency between training and validation data.

---

# 🧹 LEAK-FREE DATA PREPROCESSING

The project uses a structured preprocessing pipeline.

<div align="center">

| Processing Stage | Method |
|---|---|
| Data splitting | Stratified train-validation split |
| Numerical missing values | Median imputation |
| Categorical missing values | Most-frequent imputation |
| Numerical features | Standard scaling |
| Categorical features | One-hot encoding |
| Unknown categories | `handle_unknown="ignore"` |

</div>

### 🔐 Data Leakage Prevention

The transformation pipeline is fitted only on the training dataset.

The same fitted transformations are then applied to validation data.

This helps ensure that validation information does not influence model preprocessing.

---

# 🤖 MODELING STRATEGY

The project explores two principal modelling approaches.

<table>
<tr>
<td width="50%" valign="top">

### 🔵 Logistic Regression

**Role:** Interpretable baseline model.

Key characteristics:

- Binary classification.
- Class-weight balancing.
- Probability estimation.
- Baseline performance comparison.

</td>
<td width="50%" valign="top">

### 🟠 XGBoost

**Role:** Advanced gradient-boosting model.

Key characteristics:

- Non-linear relationships.
- Gradient boosting.
- Imbalance handling.
- Feature interaction analysis.

</td>
</tr>
</table>

### Baseline Model Example

```python
from sklearn.linear_model import LogisticRegression

logistic_model = LogisticRegression(
    class_weight="balanced",
    max_iter=1000,
    random_state=42
)

logistic_model.fit(
    X_train_processed,
    y_train
)
```

### XGBoost Imbalance Handling

The positive-class weighting strategy can be explored using:

```python
scale_pos_weight = (
    number_of_negative_samples /
    number_of_positive_samples
)
```

The value should be calculated from the training data only.

### Model Validation

The evaluation strategy includes:

- Stratified cross-validation.
- ROC-AUC comparison.
- Precision-recall analysis.
- Recall and precision.
- Confusion matrices.
- Validation-set performance comparison.

---

# 📈 MODEL PERFORMANCE & BUSINESS METRICS

A banking model should be evaluated beyond a single accuracy score.

| Metric | Why It Matters |
|---|---|
| ROC-AUC | Overall ranking ability |
| PR-AUC | Minority-class performance |
| Recall | Identifying borrowers with repayment difficulties |
| Precision | Reducing unnecessary risk flags |
| F1-Score | Balancing precision and recall |
| Confusion Matrix | Understanding classification errors |

### 📊 Planned Model Visualisations

- ROC Curve.
- Precision-Recall Curve.
- Confusion Matrix.
- Model Comparison Chart.
- Feature Importance.
- Threshold Performance Chart.

**Final model results should be inserted here after running and validating the experiments.**

---

# 🎯 BUSINESS THRESHOLD OPTIMISATION

Machine learning models generate probabilities. A decision threshold converts these probabilities into classification outcomes.

The project explores thresholds between `0.10` and `0.90`.

### Example Threshold Framework

| Threshold | Risk Interpretation |
|---|---|
| 0.10 | More sensitive positive classification |
| 0.30 | Lower decision cutoff |
| 0.50 | Standard classification threshold |
| 0.70 | Higher decision cutoff |
| 0.90 | Very high decision cutoff |

### Business Analysis

At each threshold, analyse:

- Recall.
- Precision.
- F1-score.
- False positive rate.
- False negative rate.
- Illustrative approval rate.

**Important:** This is an analytical threshold exercise, not an actual bank underwriting policy. A real lending policy requires economic cost analysis, validation, fairness assessment and regulatory review.

---

# 🧪 PROBABILITY CALIBRATION

A model can rank borrowers effectively while producing probabilities that are not well calibrated.

This project explores **Isotonic Regression** as a probability calibration method.

### Calibration Workflow

1. Generate model probability scores.
2. Use appropriate validation or cross-validation predictions.
3. Fit the calibration method without using evaluation outcomes improperly.
4. Compare calibrated and uncalibrated probabilities.
5. Examine calibration curves and probability quality.

### Why Calibration Matters

Calibration helps assess whether predicted probabilities align with observed outcome frequencies.

It can make probability-based risk analysis more meaningful, but calibrated estimates should not automatically be interpreted as guaranteed real-world probabilities of default.

---

# 🔍 EXPLAINABLE AI – SHAP

Explainability is particularly important in financial services.

**SHAP (SHapley Additive exPlanations)** provides methods to understand how features contribute to model predictions.

### 🌍 Global Explainability

Understand the features that influence predictions across a portfolio.

- SHAP summary plot.
- Feature importance.
- Feature impact distribution.
- Overall risk drivers.

### 👤 Individual Explainability

Understand why a particular application received a particular prediction.

- SHAP waterfall plot.
- Individual feature contributions.
- Positive and negative model influences.

### Banking Application

SHAP can support model review and investigation. It does not, by itself, establish fairness, regulatory compliance or a legally sufficient adverse-action explanation.

---

# 📦 MLOPS – EXPERIMENT TRACKING & MODEL MANAGEMENT

The project roadmap incorporates MLflow for experiment tracking and model management.

### MLflow Components

| Component | Purpose |
|---|---|
| Experiment Tracking | Record model experiments |
| Parameters | Track model configuration |
| Metrics | Record model performance |
| Artifacts | Store model outputs |
| SQLite | Local metadata backend |

### SQLite Tracking URI

```python
mlflow.set_tracking_uri("sqlite:///mlflow.db")
```

This configuration uses a local SQLite database for experiment metadata.

---

# 📡 MODEL MONITORING – KS TEST & PSI

In real-world financial analytics, borrower populations and data distributions can change over time.

The project explores two monitoring techniques.

<table>
<tr>
<td width="50%" valign="top">

### 📊 Kolmogorov-Smirnov Test

Compares two distributions to identify statistical differences.

**Potential use:**

Compare numerical feature distributions between reference and current datasets.

</td>
<td width="50%" valign="top">

### 📈 Population Stability Index

Measures changes in population distribution across defined bins.

**Potential use:**

Identify changes in borrower characteristics and portfolio composition.

</td>
</tr>
</table>

### Monitoring Roadmap

- Reference dataset creation.
- Current dataset comparison.
- KS statistic calculation.
- PSI calculation.
- Monitoring reports.
- Alerting and review workflow.

Automated retraining triggers are a future enhancement, not an assumed completed feature.

---

# 🛠️ TECHNOLOGY STACK

<div align="center">

### Core Development Technologies

<img src="https://skillicons.dev/icons?i=python,sklearn,mysql,git,github,vscode" alt="Technology icons" />

<br><br>

| Category | Technology |
|---|---|
| Programming | Python |
| Data Analysis | Pandas, NumPy |
| Visualisation | Matplotlib, Seaborn |
| Machine Learning | Scikit-learn |
| Gradient Boosting | XGBoost, LightGBM |
| Explainable AI | SHAP |
| Experiment Tracking | MLflow |
| Database | SQLite |
| Statistics | SciPy |
| Development | JupyterLab |
| Version Control | Git & GitHub |

</div>

---

# 📂 REPOSITORY STRUCTURE

```text
Credit-Risk-Intelligence/
│
├── data/
│   ├── HC_application_train.csv
│   ├── HC_application_test.csv
│   ├── HC_previous_application.csv
│   ├── HC_bureau.csv
│   ├── HC_bureau_balance.csv
│   ├── HC_installments_payments.csv
│   ├── HC_credit_card_balance.csv
│   └── HC_POS_CASH_balance.csv
│
├── notebooks/
│   ├── Preprocessing_merged.ipynb
│   ├── EDA_merged.ipynb
│   ├── Model_ML_Logistic_Regression.ipynb
│   ├── Model_ML_Random_Forest.ipynb
│   ├── Model_ML_XGBoost.ipynb
│   └── Model_LGBM.ipynb
│
├── artifacts/
│   └── model_outputs/
│
├── Credit_Risk_Intelligence.ipynb
├── requirements.txt
├── .gitignore
└── README.md
```

*Update this example to reflect the actual repository. Do not commit large raw datasets, local MLflow databases or unnecessary generated artifacts to GitHub.*

---

# 💻 HOW TO RUN LOCALLY

### 1. Clone the Repository

```bash
git clone https://github.com/JoseOrbitX/Credit-Risk-Intelligence.git
```

### 2. Enter the Project Directory

```bash
cd Credit-Risk-Intelligence
```

### 3. Create a Virtual Environment

```bash
python -m venv venv
```

### 4. Activate the Environment

**Windows:**

```bash
venv\Scripts\activate
```

### 5. Install Dependencies

```bash
pip install pandas numpy matplotlib seaborn scikit-learn xgboost lightgbm shap mlflow scipy jupyterlab
```

### 6. Launch JupyterLab

```bash
jupyter lab
```

### 7. Open the Main Notebook

```text
Credit_Risk_Intelligence.ipynb
```

Follow the notebook sections in order.

*The repository URL above is a proposed project URL; create the repository before using the clone command.*

---

# 🗺️ PROJECT ROADMAP

| Development Area | Planned Enhancement |
|---|---|
| Data Engineering | Additional relational behavioural features |
| Machine Learning | Model comparison and hyperparameter optimisation |
| Calibration | Isotonic calibration |
| Explainability | Global and individual SHAP analysis |
| MLOps | MLflow experiment tracking |
| Monitoring | KS and PSI analysis |
| Dashboard | Streamlit credit-risk dashboard |
| Deployment | FastAPI and Docker |
| Automation | CI/CD and monitoring workflows |

### Future Vision

<div align="center">

<img src="https://img.shields.io/badge/PHASE_01-ANALYTICS-087E8B?style=for-the-badge" />
<img src="https://img.shields.io/badge/PHASE_02-MACHINE_LEARNING-D9A441?style=for-the-badge" />
<img src="https://img.shields.io/badge/PHASE_03-EXPLAINABLE_AI-9B59B6?style=for-the-badge" />
<img src="https://img.shields.io/badge/PHASE_04-MLOPS-10213B?style=for-the-badge" />

</div>

---

# ⚖️ RESPONSIBLE AI & MODEL GOVERNANCE

Credit-risk modelling requires careful consideration of:

- Fairness and bias.
- Data privacy and security.
- Explainability and transparency.
- Model validation.
- Human oversight.
- Appropriate use of sensitive financial information.
- Ongoing monitoring and governance.

This portfolio project is intended for learning and analytical demonstration, not direct automated lending decisions.

---

# 👨‍💻 ABOUT THE AUTHOR

<div align="center">

## JOSE MATHEW

### Aspiring Financial Data Scientist | Credit Risk Analytics | BFSI

<img src="https://img.shields.io/badge/FOCUS-FINANCIAL_ANALYTICS-087E8B?style=for-the-badge" />
<img src="https://img.shields.io/badge/FOCUS-MACHINE_LEARNING-3776AB?style=for-the-badge" />
<img src="https://img.shields.io/badge/FOCUS-CREDIT_RISK-D9A441?style=for-the-badge" />

<br><br>

<a href="https://github.com/JoseOrbitX">
<img src="https://img.shields.io/badge/GitHub-JoseOrbitX-181717?style=for-the-badge&logo=github&logoColor=white" />
</a>

<br>

*Interested in applying Data Science, Python, Machine Learning and Financial Analytics to practical banking challenges.*

</div>

---

<div align="center">

# ⭐ CREDIT RISK INTELLIGENCE

### DATA · MACHINE LEARNING · FINANCIAL INSIGHTS

**Building a smarter understanding of credit risk through data and explainable AI.**

<br>

<img src="https://img.shields.io/badge/BUILT_WITH-PYTHON-3776AB?style=for-the-badge&logo=python&logoColor=white" />
<img src="https://img.shields.io/badge/POWERED_BY-MACHINE_LEARNING-087E8B?style=for-the-badge" />

<br><br>

**Designed and developed by Jose Mathew**

</div>
