import joblib
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score
)
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.metrics import ConfusionMatrixDisplay
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline
from sklearn.model_selection import GridSearchCV
from sklearn.model_selection import cross_val_predict


# Get the project root directory
project_root = Path(__file__).resolve().parent.parent

# Define the dataset path
data_path = project_root / "data" / "raw" / "Telco-Customer-Churn.csv"

# Load the dataset
df = pd.read_csv(data_path)

# Inspect the dataset
print(df.head())
print(df.shape)
print(df.columns)
print(df.info())


# Check missing values
print("\nMissing Values:")
print(df.isnull().sum())

# Check blank values in TotalCharges
print("\nBlank TotalCharges:")
print(df["TotalCharges"].str.strip().eq("").sum())

# Check customer churn distribution
print("\nChurn Distribution:")
print(df["Churn"].value_counts())

# Identify customers with blank TotalCharges
blank_charges = df[df["TotalCharges"].str.strip() == ""]

print("\nCustomers with blank TotalCharges:")
print(blank_charges[[
    "customerID",
    "tenure",
    "MonthlyCharges",
    "TotalCharges",
    "Churn"
]])

# Create a copy of the original dataset
df_clean = df.copy()

# Convert TotalCharges into numeric format
df_clean["TotalCharges"] = pd.to_numeric(
    df_clean["TotalCharges"],
    errors="coerce"
)

# Replace missing TotalCharges with 0
df_clean["TotalCharges"] = df_clean["TotalCharges"].fillna(0)

# Verify the changes
print("\nUpdated Data Types:")
print(df_clean["TotalCharges"].dtype)

print("\nRemaining Missing Values:")
print(df_clean["TotalCharges"].isnull().sum())

print("\nUpdated TotalCharges:")
print(df_clean.loc[blank_charges.index, ["tenure", "TotalCharges"]])

# Calculate customer churn distribution

churn_counts = df_clean["Churn"].value_counts()

print("\nCustomer Churn Counts:")
print(churn_counts)

# Calculate churn percentage

churn_percentage = df_clean["Churn"].value_counts(normalize=True) * 100

print("\nCustomer Churn Percentage:")
print(churn_percentage)


# Analyze churn based on contract type

contract_churn = pd.crosstab(
    df_clean["Contract"],
    df_clean["Churn"],
    normalize="index"
) * 100

print("\nChurn Percentage by Contract Type:")
print(contract_churn)


# Create customer tenure groups

def categorize_tenure(months):
    if months <= 12:
        return "New Customers"
    elif months <= 36:
        return "Medium-term Customers"
    else:
        return "Long-term Customers"


df_clean["TenureGroup"] = df_clean["tenure"].apply(categorize_tenure)


# Calculate churn percentage by tenure group

tenure_churn = pd.crosstab(
    df_clean["TenureGroup"],
    df_clean["Churn"],
    normalize="index"
) * 100

print("\nChurn Percentage by Tenure Group:")
print(tenure_churn)

# Calculate average monthly charges by churn status

monthly_charges = df_clean.groupby("Churn")["MonthlyCharges"].mean()

print("\nAverage Monthly Charges by Churn:")
print(monthly_charges)

# Analyze churn by payment method

payment_churn = pd.crosstab(
    df_clean["PaymentMethod"],
    df_clean["Churn"],
    normalize="index"
) * 100

print("\nChurn Percentage by Payment Method:")
print(payment_churn)

# Analyze churn by Internet Service

internet_churn = pd.crosstab(
    df_clean["InternetService"],
    df_clean["Churn"],
    normalize="index"
) * 100

print("\nChurn Percentage by Internet Service:")
print(internet_churn)


# Analyze churn by Online Security

security_churn = pd.crosstab(
    df_clean["OnlineSecurity"],
    df_clean["Churn"],
    normalize="index"
) * 100

print("\nChurn Percentage by Online Security:")
print(security_churn)


# Analyze churn by Tech Support

support_churn = pd.crosstab(
    df_clean["TechSupport"],
    df_clean["Churn"],
    normalize="index"
) * 100

print("\nChurn Percentage by Tech Support:")
print(support_churn)

# Analyze churn by Online Backup

backup_churn = pd.crosstab(
    df_clean["OnlineBackup"],
    df_clean["Churn"],
    normalize="index"
) * 100

print("\nChurn Percentage by Online Backup:")
print(backup_churn)

# Analyze churn by Device Protection

protection_churn = pd.crosstab(
    df_clean["DeviceProtection"],
    df_clean["Churn"],
    normalize="index"
) * 100

print("\nChurn Percentage by Device Protection:")
print(protection_churn)

# Analyze churn by Multiple Lines

multiple_lines_churn = pd.crosstab(
    df_clean["MultipleLines"],
    df_clean["Churn"],
    normalize="index"
) * 100

print("\nChurn Percentage by Multiple Lines:")
print(multiple_lines_churn)

# Average Total Charges by Churn

total_charges = df_clean.groupby("Churn")["TotalCharges"].mean()

print("\nAverage Total Charges by Churn:")
print(total_charges)


# Churn Percentage by Senior Citizen

senior_churn = pd.crosstab(
    df_clean["SeniorCitizen"],
    df_clean["Churn"],
    normalize="index"
) * 100

print("\nChurn Percentage by Senior Citizen:")
print(senior_churn)

# Calculate churn percentage by contract
contract_churn_plot = pd.crosstab(
    df_clean["Contract"],
    df_clean["Churn"],
    normalize="index"
) * 100

# Plot churn percentage
contract_churn_plot["Yes"].plot(
    kind="bar",
    figsize=(8, 5)
)

plt.title("Customer Churn Percentage by Contract Type")
plt.xlabel("Contract Type")
plt.ylabel("Churn Percentage (%)")
plt.xticks(rotation=0)
plt.tight_layout()
plt.show()


tenure_churn["Yes"].plot(
    kind="bar",
    figsize=(8, 5)
)

plt.title("Customer Churn by Tenure Group")
plt.xlabel("Tenure Group")
plt.ylabel("Churn Percentage (%)")
plt.xticks(rotation=0)
plt.tight_layout()
plt.show()


payment_churn["Yes"].plot(
    kind="bar",
    figsize=(8, 5)
)

plt.title("Customer Churn by Payment Method")
plt.xlabel("Payment Method")
plt.ylabel("Churn Percentage (%)")
plt.xticks(rotation=20)
plt.tight_layout()
plt.show()

# Feature Selection

df_model = df_clean.drop(
    columns=["customerID"]
)

print("\nOriginal Dataset Shape:", df_clean.shape)
print("Dataset Shape After Removing ID:", df_model.shape)

print("\nRemaining Columns:")
print(df_model.columns.tolist())

# Target Variable Encoding

df_model["Churn"] = df_model["Churn"].map({
    "No": 0,
    "Yes": 1
})

print("\nEncoded Churn Values:")
print(df_model["Churn"].value_counts())

print("\nChurn Data Type:")
print(df_model["Churn"].dtype)

# One-Hot Encoding Experiment

contract_encoded = pd.get_dummies(
    df_model["Contract"],
    dtype=int
)

print("\nOriginal Contract Column:")
print(df_model["Contract"].head())

print("\nEncoded Contract Columns:")
print(contract_encoded.head())


# Separate Features and Target

X = df_model.drop(
    columns=["Churn", "TenureGroup"]
)

y = df_model["Churn"]

# Identify Categorical Columns

categorical_columns = X.select_dtypes(
    include="object"
).columns

# Apply One-Hot Encoding

X_encoded = pd.get_dummies(
    X,
    columns=categorical_columns,
    dtype=int
)

print("\nOriginal Features Shape:", X.shape)
print("Encoded Features Shape:", X_encoded.shape)

print("\nEncoded Dataset:")
print(X_encoded.head())

print("\nRemaining Object Columns:")
print(X_encoded.select_dtypes(include="object").columns.tolist())


# Train-Test Split

X_train, X_test, y_train, y_test = train_test_split(
    X_encoded,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("\nTraining Features Shape:", X_train.shape)
print("Testing Features Shape:", X_test.shape)

print("\nTraining Target Shape:", y_train.shape)
print("Testing Target Shape:", y_test.shape)

print("\nTraining Churn Distribution:")
print(y_train.value_counts(normalize=True) * 100)

print("\nTesting Churn Distribution:")
print(y_test.value_counts(normalize=True) * 100)

# Separate features and target

X = df_model.drop(
    columns=["Churn", "TenureGroup"]
)

y = df_model["Churn"]



X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)


# Identify numerical and categorical features

numerical_features = [
    "tenure",
    "MonthlyCharges",
    "TotalCharges"
]

categorical_features = X.select_dtypes(
    include="object"
).columns.tolist()

print("Numerical Features:", numerical_features)
print("Categorical Features:", categorical_features)


# Create preprocessing transformer

preprocessor = ColumnTransformer(
    transformers=[
        ("num", StandardScaler(), numerical_features),
        ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_features)
    ],
    remainder="passthrough"
)

# Fit preprocessing on training data

X_train_processed = preprocessor.fit_transform(X_train)

# Transform testing data using training data rules

X_test_processed = preprocessor.transform(X_test)


print("\nProcessed Training Shape:", X_train_processed.shape)
print("Processed Testing Shape:", X_test_processed.shape)

print("\nTraining Data Sample:")
print(X_train_processed[:5])

# Create Logistic Regression model

model = LogisticRegression(
    max_iter=1000,
    random_state=42
)


# Train the model

model.fit(
    X_train_processed,
    y_train
)

print("Model training completed!")


# Make predictions on test data

y_pred = model.predict(X_test_processed)

print("First 20 Predictions:")
print(y_pred[:20])


# Predict churn probabilities

y_prob = model.predict_proba(X_test_processed)

print("First 10 Prediction Probabilities:")
print(y_prob[:10])

# Compare actual and predicted values

print("Actual Values:")
print(y_test.iloc[:20].values)

print("\nPredicted Values:")
print(y_pred[:20])

# Generate confusion matrix

cm = confusion_matrix(y_test, y_pred)

print("\nConfusion Matrix:")
print(cm)

# Calculate evaluation metrics

accuracy = accuracy_score(y_test, y_pred)

precision = precision_score(y_test, y_pred)

recall = recall_score(y_test, y_pred)

f1 = f1_score(y_test, y_pred)


print("\nModel Evaluation Metrics")
print("-----------------------")
print("Accuracy :", round(accuracy * 100, 2), "%")
print("Precision:", round(precision * 100, 2), "%")
print("Recall   :", round(recall * 100, 2), "%")
print("F1 Score :", round(f1 * 100, 2), "%")

# Visualize confusion matrix

ConfusionMatrixDisplay.from_predictions(
    y_test,
    y_pred,
    display_labels=["Stay", "Churn"],
    cmap="Blues"
)

plt.title("Logistic Regression - Confusion Matrix")
plt.tight_layout()
plt.show()


# Experiment with a lower decision threshold

custom_threshold = 0.30

y_pred_custom = (
    y_prob[:, 1] >= custom_threshold
).astype(int)

# Evaluate the new predictions

print("\nEvaluation with Threshold 0.30")
print("--------------------------------")

print(
    "Accuracy:",
    round(accuracy_score(y_test, y_pred_custom) * 100, 2), "%"
)

print(
    "Precision:",
    round(precision_score(y_test, y_pred_custom) * 100, 2), "%"
)

print(
    "Recall:",
    round(recall_score(y_test, y_pred_custom) * 100, 2), "%"
)

print(
    "F1 Score:",
    round(f1_score(y_test, y_pred_custom) * 100, 2), "%"
)

# Confusion matrix for custom threshold

cm_custom = confusion_matrix(
    y_test,
    y_pred_custom
)

print("\nConfusion Matrix - Threshold 0.30")
print(cm_custom)

ConfusionMatrixDisplay.from_predictions(
    y_test,
    y_pred_custom,
    display_labels=["Stay", "Churn"],
    cmap="Greens"
)

plt.title("Logistic Regression - Threshold 0.30")
plt.tight_layout()
plt.show()

# Decision Tree Model

dt_model = DecisionTreeClassifier(
    random_state=42,
    max_depth=5
)

dt_model.fit(X_train_processed, y_train)

# Predictions
y_pred_dt = dt_model.predict(X_test_processed)

# Evaluation
print("Decision Tree Results")
print("Accuracy:", accuracy_score(y_test, y_pred_dt))
print("Precision:", precision_score(y_test, y_pred_dt))
print("Recall:", recall_score(y_test, y_pred_dt))
print("F1 Score:", f1_score(y_test, y_pred_dt))

rf_model = RandomForestClassifier(
    n_estimators=100,
    random_state=42
)

rf_model.fit(X_train_processed, y_train)

print("Random Forest training completed!")

y_pred_rf = rf_model.predict(X_test_processed)

accuracy_rf = accuracy_score(y_test, y_pred_rf)
precision_rf = precision_score(y_test, y_pred_rf)
recall_rf = recall_score(y_test, y_pred_rf)
f1_rf = f1_score(y_test, y_pred_rf)

print("\nRandom Forest Results")
print("---------------------")
print("Accuracy:", accuracy_rf)
print("Precision:", precision_rf)
print("Recall:", recall_rf)
print("F1 Score:", f1_rf)

feature_importance = rf_model.feature_importances_

print("\nNumber of Features:", len(feature_importance))

feature_names = preprocessor.get_feature_names_out()

print(feature_names)

importance_df = pd.DataFrame({
    "Feature": feature_names,
    "Importance": feature_importance
})

importance_df = importance_df.sort_values(
    by="Importance",
    ascending=False
)

print("\nTop 15 Important Features")
print(importance_df.head(15))


top_features = importance_df.head(15)

plt.figure(figsize=(10, 7))

plt.barh(
    top_features["Feature"],
    top_features["Importance"]
)

plt.title("Top 15 Important Features - Random Forest")
plt.xlabel("Importance Score")
plt.ylabel("Features")
plt.gca().invert_yaxis()

plt.tight_layout()
plt.show()


RandomForestClassifier(
    n_estimators=100,
    random_state=42
)

rf_pipeline = Pipeline([
    ("preprocessor", preprocessor),
    ("classifier", RandomForestClassifier(random_state=42))
])


param_grid = {
    "classifier__n_estimators": [100, 200],
    "classifier__max_depth": [None, 10, 20],
    "classifier__min_samples_split": [2, 5]
}

grid_search = GridSearchCV(
    estimator=rf_pipeline,
    param_grid=param_grid,
    cv=5,
    scoring="f1",
    n_jobs=-1,
    verbose=1
)


grid_search.fit(X_train, y_train)

print("\nBest Parameters:")
print(grid_search.best_params_)

print("\nBest Cross-Validation F1 Score:")
print(grid_search.best_score_)

best_rf_model = grid_search.best_estimator_

y_pred_tuned = best_rf_model.predict(X_test)

accuracy_tuned = accuracy_score(y_test, y_pred_tuned)
precision_tuned = precision_score(y_test, y_pred_tuned)
recall_tuned = recall_score(y_test, y_pred_tuned)
f1_tuned = f1_score(y_test, y_pred_tuned)

print("\nTuned Random Forest Results")
print("---------------------------")
print("Accuracy:", accuracy_tuned)
print("Precision:", precision_tuned)
print("Recall:", recall_tuned)
print("F1 Score:", f1_tuned)


ConfusionMatrixDisplay.from_predictions(
    y_test,
    y_pred_tuned,
    display_labels=["Stay", "Churn"],
    cmap="Greens"
)

plt.title("Tuned Random Forest - Confusion Matrix")
plt.tight_layout()
plt.show()

print("\nLogistic Regression")
print(confusion_matrix(y_test, y_pred))

print("\nTuned Random Forest")
print(confusion_matrix(y_test, y_pred_tuned))

lr_pipeline = Pipeline([
    ("preprocessor", preprocessor),
    ("classifier", LogisticRegression(
        max_iter=1000,
        random_state=42
    ))
])

y_train_prob_cv = cross_val_predict(
    lr_pipeline,
    X_train,
    y_train,
    cv=5,
    method="predict_proba",
    n_jobs=-1
)

print("Cross-validation predictions generated!")
print("Shape:", y_train_prob_cv.shape)

thresholds = [0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60]

threshold_results = []

for threshold in thresholds:

    y_train_pred_cv = (
        y_train_prob_cv[:, 1] >= threshold
    ).astype(int)

    precision = precision_score(
        y_train, y_train_pred_cv
    )

    recall = recall_score(
        y_train, y_train_pred_cv
    )

    f1 = f1_score(
        y_train, y_train_pred_cv
    )

    threshold_results.append({
        "Threshold": threshold,
        "Precision": precision,
        "Recall": recall,
        "F1 Score": f1
    })

threshold_df = pd.DataFrame(threshold_results)

print("\nThreshold Comparison")
print(threshold_df.round(4).to_string(index=False))

# Train final candidate model
lr_pipeline.fit(X_train, y_train)

# Predict churn probabilities
y_test_prob = lr_pipeline.predict_proba(X_test)[:, 1]

# Apply selected threshold
selected_threshold = 0.30

y_pred_final = (
    y_test_prob >= selected_threshold
).astype(int)

accuracy_final = accuracy_score(y_test, y_pred_final)
precision_final = precision_score(y_test, y_pred_final)
recall_final = recall_score(y_test, y_pred_final)
f1_final = f1_score(y_test, y_pred_final)

print("\nFinal Logistic Regression Results")
print("---------------------------------")
print("Threshold:", selected_threshold)
print("Accuracy:", accuracy_final)
print("Precision:", precision_final)
print("Recall:", recall_final)
print("F1 Score:", f1_final)

print("\nFinal Confusion Matrix")
print(confusion_matrix(y_test, y_pred_final))

model_path = project_root / "models" / "customer_churn_model.pkl"

model_path.parent.mkdir(parents=True, exist_ok=True)

joblib.dump(lr_pipeline, model_path)

print("Final model saved successfully!")
print("Saved at:", model_path)