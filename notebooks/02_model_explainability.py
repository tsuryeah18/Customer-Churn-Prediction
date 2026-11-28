
# ============================================================
# CUSTOMER CHURN PREDICTION
# COMPLETE SHAP MODEL EXPLAINABILITY
# ============================================================

import pandas as pd
import joblib
import shap
import matplotlib.pyplot as plt

from pathlib import Path
from sklearn.model_selection import train_test_split


# ============================================================
# 1. PROJECT PATHS
# ============================================================

project_root = Path(__file__).resolve().parent.parent

data_path = (
    project_root
    / "data"
    / "raw"
    / "Telco-Customer-Churn.csv"
)

model_path = (
    project_root
    / "models"
    / "customer_churn_model.pkl"
)

reports_path = project_root / "reports"
reports_path.mkdir(parents=True, exist_ok=True)


# ============================================================
# 2. LOAD AND PREPARE DATASET
# ============================================================

df = pd.read_csv(data_path)

df["TotalCharges"] = pd.to_numeric(
    df["TotalCharges"],
    errors="coerce"
)

df["TotalCharges"] = df["TotalCharges"].fillna(0)

df_model = df.drop(columns=["customerID"])

df_model["Churn"] = df_model["Churn"].map({
    "No": 0,
    "Yes": 1
})

X = df_model.drop(columns=["Churn"])
y = df_model["Churn"]

print("Dataset prepared successfully!")


# ============================================================
# 3. RECREATE TRAIN-TEST SPLIT
# ============================================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)


# ============================================================
# 4. LOAD TRAINED MODEL
# ============================================================

model = joblib.load(model_path)

print("Model loaded successfully!")


# ============================================================
# 5. EXTRACT PREPROCESSOR AND CLASSIFIER
# ============================================================

preprocessor = model.named_steps["preprocessor"]

classifier = model.named_steps["classifier"]

X_train_processed = preprocessor.transform(X_train)

X_test_processed = preprocessor.transform(X_test)

print("Feature transformation completed!")


# ============================================================
# 6. CONVERT TRANSFORMED DATA INTO DATAFRAMES
# ============================================================

if hasattr(X_train_processed, "toarray"):
    X_train_processed = X_train_processed.toarray()

if hasattr(X_test_processed, "toarray"):
    X_test_processed = X_test_processed.toarray()

feature_names = preprocessor.get_feature_names_out()

X_train_df = pd.DataFrame(
    X_train_processed,
    columns=feature_names,
    index=X_train.index
)

X_test_df = pd.DataFrame(
    X_test_processed,
    columns=feature_names,
    index=X_test.index
)

print("Training shape:", X_train_df.shape)
print("Testing shape:", X_test_df.shape)


# ============================================================
# 7. SELECT BACKGROUND AND EXPLANATION DATA
# ============================================================

background_data = X_train_df.sample(
    n=100,
    random_state=42
)

explanation_data = X_test_df.sample(
    n=200,
    random_state=42
)


# ============================================================
# 8. CREATE SHAP EXPLAINER
# ============================================================

explainer = shap.LinearExplainer(
    classifier,
    background_data
)

shap_values = explainer(explanation_data)

print("SHAP values calculated successfully!")


# ============================================================
# 9. GLOBAL FEATURE IMPORTANCE
# ============================================================

feature_importance = pd.DataFrame({
    "Feature": feature_names,
    "Mean_SHAP_Value": abs(shap_values.values).mean(axis=0)
})

feature_importance = feature_importance.sort_values(
    by="Mean_SHAP_Value",
    ascending=False
)

print("\nTOP 10 INFLUENTIAL FEATURES")
print("===========================")

print(
    feature_importance.head(10).to_string(index=False)
)


# ============================================================
# 10. FEATURE IMPORTANCE VISUALIZATION
# ============================================================

top_features = feature_importance.head(10).sort_values(
    by="Mean_SHAP_Value"
)

plt.figure(figsize=(10, 6))

plt.barh(
    top_features["Feature"],
    top_features["Mean_SHAP_Value"]
)

plt.title("Top 10 Features by Mean Absolute SHAP Value")
plt.xlabel("Mean Absolute SHAP Value")
plt.ylabel("Features")

plt.tight_layout()

plt.savefig(
    reports_path / "shap_feature_importance.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()


# ============================================================
# 11. FEATURE DIRECTION ANALYSIS
# ============================================================

mean_shap_values = shap_values.values.mean(axis=0)

feature_direction = pd.DataFrame({
    "Feature": feature_names,
    "Mean_SHAP_Value": mean_shap_values
})

feature_direction["Influence"] = feature_direction[
    "Mean_SHAP_Value"
].apply(
    lambda value: (
        "Pushes Towards Churn"
        if value > 0
        else "Pushes Away From Churn"
    )
)

feature_direction = feature_direction.sort_values(
    by="Mean_SHAP_Value",
    ascending=False
)

print("\nFEATURE DIRECTION ANALYSIS")
print("==========================")

print(
    feature_direction.head(15).to_string(index=False)
)


# ============================================================
# 12. SHAP BEESWARM SUMMARY PLOT
# ============================================================

plt.figure()

shap.plots.beeswarm(
    shap_values,
    max_display=15,
    show=False
)

plt.title("SHAP Feature Impact on Customer Churn")

plt.tight_layout()

plt.savefig(
    reports_path / "shap_beeswarm.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()


# ============================================================
# 13. INDIVIDUAL CUSTOMER ANALYSIS
# ============================================================

customer_position = 0

customer = X_test.iloc[[customer_position]]

customer_probability = model.predict_proba(customer)[0][1]

selected_threshold = 0.30

print("\nINDIVIDUAL CUSTOMER ANALYSIS")
print("============================")

print(
    "Estimated Churn Probability:",
    f"{customer_probability * 100:.2f}%"
)

if customer_probability >= selected_threshold:
    print("Prediction: Likely to Churn")
else:
    print("Prediction: Likely to Stay")

print("Selected Threshold:", selected_threshold)

print("\nCUSTOMER DETAILS")
print("================")

print(customer.T)


# ============================================================
# 14. INDIVIDUAL CUSTOMER SHAP WATERFALL
# ============================================================

print("\nGenerating Waterfall Plot...")

shap.plots.waterfall(
    shap_values[customer_position],
    max_display=15,
    show=False
)

plt.title("SHAP Explanation for Individual Customer")

plt.tight_layout()

plt.savefig(
    reports_path / "shap_individual_waterfall.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()


# ============================================================
# 15. COMPLETION
# ============================================================

print("\n====================================")
print("SHAP EXPLAINABILITY COMPLETED!")
print("====================================")

print("Generated Reports:")
print("1. shap_feature_importance.png")
print("2. shap_beeswarm.png")
print("3. shap_individual_waterfall.png")
