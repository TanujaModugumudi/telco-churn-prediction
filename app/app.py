import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import shap
import joblib
import warnings
warnings.filterwarnings('ignore')

# ── Page config — must be first streamlit command ──────────────────
st.set_page_config(
    page_title = "Telco Churn Predictor",
    page_icon  = "📡",
    layout     = "wide"
)

# @st.cache_resource means it loads only ONCE
# not on every user interaction — keeps app fast
@st.cache_resource
def load_artifacts():
    model         = joblib.load('../models/best_model.pkl')
    scaler        = joblib.load('../models/scaler.pkl')
    explainer     = joblib.load('../models/shap_explainer.pkl')
    feature_names = joblib.load('../models/feature_names.pkl')
    threshold     = joblib.load('../models/best_threshold.pkl')
    return model, scaler, explainer, feature_names, threshold

model, scaler, explainer, feature_names, threshold = load_artifacts()



st.sidebar.title("📡 Telco Churn Predictor")
st.sidebar.markdown("---")

page = st.sidebar.radio(
    "Navigate",
    ["🔍 Predict Churn",
     "📊 Model Insights"]
)

st.sidebar.markdown("---")
st.sidebar.markdown(
    "**Model:** LightGBM\n\n"
    "**Threshold:** {:.2f}\n\n"
    "**ROC-AUC:** 82.80%\n\n"
    "**Recall:** 78.88%".format(threshold)
)


if page == "🔍 Predict Churn":

    st.title("🔍 Customer Churn Prediction")
    st.markdown("Fill in the customer details below to predict churn risk.")
    st.markdown("---")

    # ── Input Form ─────────────────────────────────────────────────
    col1, col2, col3 = st.columns(3)

    with col1:
        st.subheader("👤 Demographics")
        gender         = st.selectbox("Gender", ["Male", "Female"])
        senior_citizen = st.selectbox("Senior Citizen", ["No", "Yes"])
        partner        = st.selectbox("Has Partner", ["Yes", "No"])
        dependents     = st.selectbox("Has Dependents", ["Yes", "No"])

    with col2:
        st.subheader("📞 Services")
        tenure           = st.slider("Tenure (months)", 0, 72, 12)
        phone_service    = st.selectbox("Phone Service", ["Yes", "No"])
        multiple_lines   = st.selectbox("Multiple Lines",
                           ["No", "Yes", "No phone service"])
        internet_service = st.selectbox("Internet Service",
                           ["DSL", "Fiber optic", "No"])
        online_security  = st.selectbox("Online Security",
                           ["No", "Yes", "No internet service"])
        online_backup    = st.selectbox("Online Backup",
                           ["Yes", "No", "No internet service"])

    with col3:
        st.subheader("💳 Billing")
        device_protection = st.selectbox("Device Protection",
                            ["Yes", "No", "No internet service"])
        tech_support      = st.selectbox("Tech Support",
                            ["No", "Yes", "No internet service"])
        streaming_tv      = st.selectbox("Streaming TV",
                            ["Yes", "No", "No internet service"])
        streaming_movies  = st.selectbox("Streaming Movies",
                            ["No", "Yes", "No internet service"])
        contract          = st.selectbox("Contract Type",
                            ["Month-to-month", "One year", "Two year"])
        paperless_billing = st.selectbox("Paperless Billing", ["Yes", "No"])
        payment_method    = st.selectbox("Payment Method", [
                            "Electronic check", "Mailed check",
                            "Bank transfer (automatic)",
                            "Credit card (automatic)"])
        monthly_charges   = st.slider("Monthly Charges ($)", 0.0, 120.0, 65.0)
        total_charges     = st.slider("Total Charges ($)",
                            0.0, 9000.0, float(monthly_charges * tenure))

    st.markdown("---")
    predict_btn = st.button("🚀 Predict Churn", use_container_width=True)

    # ── Prediction Logic ───────────────────────────────────────────
    if predict_btn:

        # Build raw input dict matching original dataset columns
        raw_input = {
            'SeniorCitizen'   : 1 if senior_citizen == "Yes" else 0,
            'MonthlyCharges'  : monthly_charges,
            'TotalCharges'    : total_charges,
            'Churn'           : 0,  # placeholder, will be dropped
            'gender_Male'                              : int(gender == "Male"),
            'Partner_Yes'                              : int(partner == "Yes"),
            'Dependents_Yes'                           : int(dependents == "Yes"),
            'PhoneService_Yes'                         : int(phone_service == "Yes"),
            'MultipleLines_No phone service'           : int(multiple_lines == "No phone service"),
            'MultipleLines_Yes'                        : int(multiple_lines == "Yes"),
            'InternetService_Fiber optic'              : int(internet_service == "Fiber optic"),
            'InternetService_No'                       : int(internet_service == "No"),
            'OnlineSecurity_No internet service'       : int(online_security == "No internet service"),
            'OnlineSecurity_Yes'                       : int(online_security == "Yes"),
            'OnlineBackup_No internet service'         : int(online_backup == "No internet service"),
            'OnlineBackup_Yes'                         : int(online_backup == "Yes"),
            'DeviceProtection_No internet service'     : int(device_protection == "No internet service"),
            'DeviceProtection_Yes'                     : int(device_protection == "Yes"),
            'TechSupport_No internet service'          : int(tech_support == "No internet service"),
            'TechSupport_Yes'                          : int(tech_support == "Yes"),
            'StreamingTV_No internet service'          : int(streaming_tv == "No internet service"),
            'StreamingTV_Yes'                          : int(streaming_tv == "Yes"),
            'StreamingMovies_No internet service'      : int(streaming_movies == "No internet service"),
            'StreamingMovies_Yes'                      : int(streaming_movies == "Yes"),
            'Contract_One year'                        : int(contract == "One year"),
            'Contract_Two year'                        : int(contract == "Two year"),
            'PaperlessBilling_Yes'                     : int(paperless_billing == "Yes"),
            'PaymentMethod_Credit card (automatic)'    : int(payment_method == "Credit card (automatic)"),
            'PaymentMethod_Electronic check'           : int(payment_method == "Electronic check"),
            'PaymentMethod_Mailed check'               : int(payment_method == "Mailed check"),
            'tenure_group_1 - 12'                      : int(0  <= tenure <= 12),
            'tenure_group_13 - 24'                     : int(13 <= tenure <= 24),
            'tenure_group_25 - 36'                     : int(25 <= tenure <= 36),
            'tenure_group_37 - 48'                     : int(37 <= tenure <= 48),
            'tenure_group_49 - 60'                     : int(49 <= tenure <= 60),
            'tenure_group_61 - 72'                     : int(61 <= tenure <= 72),
        }

        # Build dataframe and align with feature names
        input_df = pd.DataFrame([raw_input])
        input_df = input_df.drop('Churn', axis=1)

        # Add any missing columns as 0
        for col in feature_names:
            if col not in input_df.columns:
                input_df[col] = 0

        # Reorder columns to match training data
        input_df = input_df[feature_names]

        # Scale
        input_scaled    = scaler.transform(input_df)
        input_scaled_df = pd.DataFrame(input_scaled, columns=feature_names)

        # Predict
        churn_prob  = model.predict_proba(input_scaled)[:, 1][0]
        churn_pred  = int(churn_prob >= threshold)

        # ── Results Display ────────────────────────────────────────
        st.markdown("## 📋 Prediction Result")
        res_col1, res_col2, res_col3 = st.columns(3)

        with res_col1:
            st.metric("Churn Probability",
                      f"{churn_prob*100:.1f}%")
        with res_col2:
            st.metric("Decision Threshold",
                      f"{threshold:.2f}")
        with res_col3:
            if churn_pred == 1:
                st.error("⚠️ HIGH RISK — Likely to Churn")
            else:
                st.success("✅ LOW RISK — Likely to Stay")

        # Risk gauge bar
        st.markdown("### Churn Risk Level")
        st.progress(float(churn_prob))

        # ── SHAP Waterfall ─────────────────────────────────────────
        st.markdown("### 🔎 Why this prediction?")
        st.caption("SHAP explanation — red bars push toward churn, "
                   "blue bars push away from churn")

        shap_vals_input = explainer.shap_values(input_scaled_df)

        if isinstance(shap_vals_input, list):
            sv = shap_vals_input[1][0]
            bv = explainer.expected_value[1]
        else:
            sv = shap_vals_input[0]
            bv = explainer.expected_value

        fig, ax = plt.subplots(figsize=(10, 6))
        shap.plots.waterfall(
            shap.Explanation(
                values        = sv,
                base_values   = bv,
                data          = input_scaled_df.iloc[0],
                feature_names = feature_names
            ),
            show=False
        )
        plt.tight_layout()
        st.pyplot(fig)
        plt.close()


elif page == "📊 Model Insights":

    st.title("📊 Model Insights & Performance")
    st.markdown("---")

    tab1, tab2, tab3, tab4 = st.tabs([
        "📈 Model Comparison",
        "🔀 Confusion Matrices",
        "📉 ROC Curves",
        "🧠 SHAP Analysis"
    ])

    with tab1:
        st.subheader("Model Comparison — Before vs After SMOTE")
        st.image('../data/model_comparison.png', use_column_width=True)
        st.markdown("""
        **Key Takeaway:** SMOTE consistently improved Recall across all models,
        confirming that handling class imbalance helped the model better
        identify churners.
        """)

    with tab2:
        st.subheader("Confusion Matrices — All Models After SMOTE")
        st.image('../data/confusion_matrices.png', use_column_width=True)

    with tab3:
        st.subheader("ROC Curves — All Models")
        st.image('../data/roc_curves.png', use_column_width=True)
        st.markdown("**LightGBM and Logistic Regression lead with ROC-AUC ~83%**")

    with tab4:
        st.subheader("SHAP — Global Feature Importance")
        st.image('../data/shap_feature_importance.png', use_column_width=True)
        st.subheader("SHAP — Summary Beeswarm Plot")
        st.image('../data/shap_summary_plot.png', use_column_width=True)
        st.markdown("""
        **Top insight:** `Contract_Month-to-month` is the strongest
        churn driver. Customers on month-to-month contracts have
        zero switching cost and churn at a significantly higher rate.
        """)




    st.markdown("---")
    st.markdown("Built by **Your Name** | [GitHub](https://github.com/yourusername/telco-churn-prediction)")
