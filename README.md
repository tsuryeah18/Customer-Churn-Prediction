# Customer Churn Analysis & Prediction

## Project Overview

Customer churn is a major challenge for subscription-based businesses. Understanding why customers leave helps businesses identify potential churn risks and improve customer retention strategies.

This project focuses on analyzing customer behavior and developing a Machine Learning model to predict whether a customer is likely to leave a telecommunications service.

The project combines Exploratory Data Analysis (EDA), Machine Learning, model evaluation, explainable AI (SHAP), and an interactive Streamlit application.

## Project Objectives

- Analyze customer data to identify patterns associated with churn.
- Perform data cleaning and preprocessing.
- Explore and compare multiple Machine Learning algorithms.
- Evaluate model performance using classification metrics.
- Optimize the classification threshold to improve churn detection.
- Interpret model predictions using SHAP.
- Build an interactive application for customer churn prediction.

## Dataset

**Dataset:** Telco Customer Churn

The dataset contains 7,043 customer records and 21 original columns, including:

- Customer demographics
- Account information
- Subscription details
- Internet and phone services
- Monthly and total charges
- Customer churn status

**Target variable:** `Churn`

- `Yes` – Customer discontinued the service.
- `No` – Customer continued using the service.

The `customerID` column was excluded from model training because it is an identifier rather than a meaningful predictive feature.

Place the dataset in:

`data/raw/Telco-Customer-Churn.csv`

## Technologies & Libraries

- **Programming Language:** Python
- **Data Analysis:** Pandas, NumPy
- **Data Visualization:** Matplotlib, Seaborn
- **Machine Learning:** Scikit-learn
- **Model Explainability:** SHAP
- **Model Serialization:** Joblib
- **Web Application:** Streamlit

## Project Workflow

### 1. Exploratory Data Analysis (EDA)

Analyzed customer characteristics and explored relationships between customer attributes and churn.

Key observations:

- Month-to-month contract customers showed a higher churn rate than customers with longer contracts.
- Customers with shorter tenure were more likely to churn.
- Customers with higher monthly charges showed a higher average churn rate.
- Electronic check users had a higher churn rate compared with customers using automatic payment methods.
- Customers without online security and technical support showed higher churn rates.

These findings represent observed associations in the dataset and do not establish causation.

### 2. Data Preprocessing

- Handled missing values in the `TotalCharges` column.
- Converted `TotalCharges` into a numeric data type.
- Removed the customer identifier from model features.
- Encoded the target variable.
- Applied StandardScaler to numerical features.
- Applied OneHotEncoder to categorical features.
- Used a Scikit-learn ColumnTransformer and Pipeline to organize preprocessing and model training.

### 3. Model Development & Comparison

The following classification algorithms were explored:

- Logistic Regression
- Decision Tree
- Random Forest
- Hyperparameter tuning using GridSearchCV for Random Forest

Logistic Regression was selected for the final model based on its performance and the results obtained through threshold optimization.

### 4. Model Evaluation & Threshold Optimization

The classification threshold was adjusted from the default 0.50 to 0.30 to improve the detection of potential churners.

**Final Logistic Regression model results at threshold 0.30:**

| Metric | Score |
|---|---:|
| Accuracy | 74.95% |
| Precision | 51.93% |
| Recall | 75.40% |
| F1 Score | 61.50% |

**Confusion Matrix:**

| | Predicted No Churn | Predicted Churn |
|---|---:|---:|
| Actual No Churn | 774 | 261 |
| Actual Churn | 92 | 282 |

The selected threshold improves churn detection by identifying more actual churners, while also increasing false-positive predictions.

The threshold represents a trade-off between identifying churners and avoiding incorrect churn alerts.

### 