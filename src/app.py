
import streamlit as st
import joblib
import pandas as pd
from pathlib import Path

# --------------------------------
# 1. Project Setup and Model Loading
# --------------------------------

project_root = Path(__file__).resolve().parent.parent

model_path = project_root / "models" / "customer_churn_model.pkl"

model = joblib.load(model_path)

# --------------------------------
# 2. Page Configuration
# --------------------------------

st.set_page_config(
    page_title="Customer Churn Prediction",
    page_icon="📊",
    layout="wide"
)

st.title("Customer Churn Prediction")

st.write(
    "Enter customer details to estimate their "
    "likelihood of leaving the service."
)

st.divider()

# --------------------------------
# 3. Customer Input Form
# --------------------------------

st.subheader("Customer Information")

with st.form("customer_form"):

    col1, col2, col3 = st.columns(3)

    # Column 1: Basic Customer Information

    with col1:
        gender = st.selectbox("Gender", ["Female", "Male"])
        senior_citizen = st.selectbox("Senior Citizen", [0, 1])
        partner = st.selectbox("Partner", ["Yes", "No"])
        dependents = st.selectbox("Dependents", ["Yes", "No"])
        tenure = st.slider("Tenure (Months)", 0, 72, 12)
        phone_service = st.selectbox("Phone Service", ["Yes", "No"])

        if phone_service == "No":
            multiple_lines = st.selectbox(
                "Multiple Lines", ["No phone service"]
            )
        else:
            multiple_lines = st.selectbox(
                "Multiple Lines", ["No", "Yes"]
            )

    with col2:
        internet_service = st.selectbox(
            "Internet Service", ["DSL", "Fiber optic", "No"]
        )

        if internet_service == "No":
            online_security = st.selectbox(
                "Online Security", ["No internet service"]
            )
            online_backup = st.selectbox(
                "Online Backup", ["No internet service"]
            )
            device_protection = st.selectbox(
                "Device Protection", ["No internet service"]
            )
            tech_support = st.selectbox(
                "Tech Support", ["No internet service"]
            )
            streaming_tv = st.selectbox(
                "Streaming TV", ["No internet service"]
            )
            streaming_movies = st.selectbox(
                "Streaming Movies", ["No internet service"]
            )
        else:
            online_security = st.selectbox(
                "Online Security", ["No", "Yes"]
            )
            online_backup = st.selectbox(
                "Online Backup", ["No", "Yes"]
            )
            device_protection = st.selectbox(
                "Device Protection", ["No", "Yes"]
            )
            tech_support = st.selectbox(
                "Tech Support", ["No", "Yes"]
            )
            streaming_tv = st.selectbox(
                "Streaming TV", ["No", "Yes"]
            )
            streaming_movies = st.selectbox(
                "Streaming Movies", ["No", "Yes"]
            )


    # Column 3: Contract and Billing Information

    with col3:

        contract = st.selectbox(
            "Contract",
            ["Month-to-month", "One year", "Two year"]
        )

        paperless_billing = st.selectbox(
            "Paperless Billing",
            ["Yes", "No"]
        )

        payment_method = st.selectbox(
            "Payment Method",
            [
                "Electronic check",
                "Mailed check",
                "Bank transfer (automatic)",
                "Credit card (automatic)"
            ]
        )

        monthly_charges = st.number_input(
            "Monthly Charges",
            min_value=0.0,
            value=70.0
        )

        total_charges = st.number_input(
            "Total Charges",
            min_value=0.0,
            value=1000.0
        )

    # Form Submit Button

    submitted = st.form_submit_button(
        "Predict Customer Churn",
        type="primary"
    )

# --------------------------------
# 4. Prediction
# --------------------------------

if submitted:

    customer_data = pd.DataFrame([{

        "gender": gender,
        "SeniorCitizen": senior_citizen,
        "Partner": partner,
        "Dependents": dependents,
        "tenure": tenure,
        "PhoneService": phone_service,
        "MultipleLines": multiple_lines,
        "InternetService": internet_service,
        "OnlineSecurity": online_security,
        "OnlineBackup": online_backup,
        "DeviceProtection": device_protection,
        "TechSupport": tech_support,
        "StreamingTV": streaming_tv,
        "StreamingMovies": streaming_movies,
        "Contract": contract,
        "PaperlessBilling": paperless_billing,
        "PaymentMethod": payment_method,
        "MonthlyCharges": monthly_charges,
        "TotalCharges": total_charges

    }])

    # Get Churn Probability

    churn_probability = model.predict_proba(
        customer_data
    )[0][1]

    selected_threshold = 0.30

    # --------------------------------
    # 5. Prediction Result
    # --------------------------------

    st.divider()

    st.subheader("Prediction Result")

    col1, col2 = st.columns(2)

    with col1:

        st.metric(
            "Estimated Churn Probability",
            f"{churn_probability * 100:.2f}%"
        )

    with col2:

        st.metric(
            "Selected Decision Threshold",
            f"{selected_threshold * 100:.0f}%"
        )

    st.progress(float(churn_probability))

    if churn_probability >= selected_threshold:

        st.error("Customer is Likely to Churn")

        st.write(
            "The estimated churn probability is at or "
            "above the selected decision threshold."
        )

    else:

        st.success("Customer is Likely to Stay")

        st.write(
            "The estimated churn probability is below "
            "the selected decision threshold."
        )

    st.caption(
        "Note: This is a machine learning estimate, "
        "not a guarantee of future customer behaviour."
    )
