import streamlit as st
import pandas as pd
import numpy as np
import joblib
import os
import matplotlib.pyplot as plt

st.set_page_config(page_title="Customer Churn Predictor", layout="wide", initial_sidebar_state="expanded")

st.markdown("""
<style>
    .stApp {
        background: linear-gradient(180deg, #0F1229 0%, #181C3A 100%);
    }
    div[data-testid="stMetric"] {
        background: linear-gradient(135deg, #1E2350 0%, #2A2F6B 100%);
        border-radius: 14px;
        padding: 18px;
        border-left: 5px solid #6C5CE7;
        box-shadow: 0 4px 14px rgba(108,92,231,0.25);
    }
    div[data-testid="stMetricLabel"] {
        font-weight: 600;
        color: #B8B8D4;
    }
    div[data-testid="stMetricValue"] {
        color: #F5F5FA;
    }
    .stTabs [data-baseweb="tab-list"] {
        gap: 8px;
        background-color: transparent;
    }
    .stTabs [data-baseweb="tab"] {
        border-radius: 10px 10px 0 0;
        padding: 10px 18px;
        background-color: #1E2350;
        font-weight: 600;
        color: #B8B8D4;
    }
    .stTabs [aria-selected="true"] {
        background: linear-gradient(135deg, #6C5CE7 0%, #A162E8 50%, #E056A0 100%) !important;
        color: white !important;
    }
    section[data-testid="stSidebar"] {
        background: linear-gradient(180deg, #14183A 0%, #1E2350 100%);
        border-right: 1px solid #2A2F6B;
    }
    section[data-testid="stSidebar"] h1 {
        background: linear-gradient(135deg, #6C5CE7, #E056A0);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
    }
    div.stButton > button {
        background: linear-gradient(135deg, #6C5CE7 0%, #A162E8 100%);
        color: white;
        border: none;
        border-radius: 10px;
        font-weight: 600;
        box-shadow: 0 4px 14px rgba(108,92,231,0.4);
    }
    h1, h2, h3 {
        color: #F5F5FA;
    }
    p, label, .stMarkdown {
        color: #D4D4E8;
    }
    .stAlert {
        border-radius: 10px;
    }
    div[data-testid="stExpander"] {
        background-color: #1E2350;
        border-radius: 10px;
        border: 1px solid #2A2F6B;
    }
</style>
""", unsafe_allow_html=True)


BASE_DIR = os.path.dirname(os.path.abspath(__file__))


@st.cache_resource
def load_model():
    model = joblib.load(os.path.join(BASE_DIR, "churn_model.pkl"))
    columns = joblib.load(os.path.join(BASE_DIR, "churn_columns.pkl"))
    return model, columns


@st.cache_resource
def load_comparison_data():
    return joblib.load(os.path.join(BASE_DIR, "comparison_data.pkl"))


model, columns = load_model()
comparison_data = load_comparison_data()

feature_importance = pd.Series(model.coef_[0], index=columns).sort_values(key=abs, ascending=False)


def build_input_row(gender, senior_citizen, partner, dependents, tenure, phone_service,
                     paperless_billing, monthly_charges, total_charges, multiple_lines,
                     internet_service, online_security, online_backup, device_protection,
                     tech_support, streaming_tv, streaming_movies, contract, payment_method):
    row = {
        "gender": 1 if gender == "Male" else 0,
        "SeniorCitizen": 1 if senior_citizen == "Yes" else 0,
        "Partner": 1 if partner == "Yes" else 0,
        "Dependents": 1 if dependents == "Yes" else 0,
        "tenure": tenure,
        "PhoneService": 1 if phone_service == "Yes" else 0,
        "PaperlessBilling": 1 if paperless_billing == "Yes" else 0,
        "MonthlyCharges": monthly_charges,
        "TotalCharges": total_charges,
    }
    onehot_fields = {
        "MultipleLines": (["No phone service", "Yes"], multiple_lines),
        "InternetService": (["Fiber optic", "No"], internet_service),
        "OnlineSecurity": (["No internet service", "Yes"], online_security),
        "OnlineBackup": (["No internet service", "Yes"], online_backup),
        "DeviceProtection": (["No internet service", "Yes"], device_protection),
        "TechSupport": (["No internet service", "Yes"], tech_support),
        "StreamingTV": (["No internet service", "Yes"], streaming_tv),
        "StreamingMovies": (["No internet service", "Yes"], streaming_movies),
        "Contract": (["One year", "Two year"], contract),
        "PaymentMethod": (["Credit card (automatic)", "Electronic check", "Mailed check"], payment_method),
    }
    for field, (categories, value) in onehot_fields.items():
        for cat in categories:
            row[f"{field}_{cat}"] = 1 if value == cat else 0
    return row


def predict_risk(row):
    input_df = pd.DataFrame([row]).reindex(columns=columns, fill_value=0)
    probability = model.predict_proba(input_df)[0][1]
    return probability * 100


# ============================================================
# SIDEBAR NAVIGATION
# ============================================================
with st.sidebar:
    st.title("📉 Churn Predictor")
    page = st.radio(
        "Navigate",
        ["🔍 Single Prediction", "📁 Batch Prediction", "📊 Model Insights"],
        label_visibility="collapsed"
    )
    st.divider()

    if page == "🔍 Single Prediction":
        st.subheader("Customer Profile")

        st.markdown("**Demographics**")
        gender = st.selectbox("Gender", ["Male", "Female"])
        senior_citizen = st.selectbox("Senior Citizen", ["No", "Yes"])
        partner = st.selectbox("Has Partner", ["No", "Yes"])
        dependents = st.selectbox("Has Dependents", ["No", "Yes"])

        st.markdown("**Account**")
        tenure = st.slider("Tenure (months)", 0, 72, 12)
        monthly_charges = st.slider("Monthly Charges ($)", 18.0, 120.0, 65.0)
        total_charges = st.number_input("Total Charges ($)", 0.0, 10000.0, float(tenure * monthly_charges))
        contract = st.selectbox("Contract Type", ["Month-to-month", "One year", "Two year"])
        payment_method = st.selectbox("Payment Method", [
            "Electronic check", "Mailed check", "Bank transfer (automatic)", "Credit card (automatic)"
        ])
        paperless_billing = st.selectbox("Paperless Billing", ["No", "Yes"])

        st.markdown("**Services**")
        phone_service = st.selectbox("Phone Service", ["No", "Yes"])
        multiple_lines = st.selectbox("Multiple Lines", ["No", "Yes", "No phone service"])
        internet_service = st.selectbox("Internet Service", ["DSL", "Fiber optic", "No"])
        online_security = st.selectbox("Online Security", ["No", "Yes", "No internet service"])
        online_backup = st.selectbox("Online Backup", ["No", "Yes", "No internet service"])
        device_protection = st.selectbox("Device Protection", ["No", "Yes", "No internet service"])
        tech_support = st.selectbox("Tech Support", ["No", "Yes", "No internet service"])
        streaming_tv = st.selectbox("Streaming TV", ["No", "Yes", "No internet service"])
        streaming_movies = st.selectbox("Streaming Movies", ["No", "Yes", "No internet service"])

        predict_clicked = st.button("🔍 Predict Churn Risk", width='stretch', type="primary")


# ============================================================
# PAGE: SINGLE PREDICTION
# ============================================================
if page == "🔍 Single Prediction":
    st.title("Customer Churn Risk Predictor")
    st.write("Fill in the customer profile in the sidebar, then click **Predict Churn Risk**.")

    if predict_clicked:
        row = build_input_row(gender, senior_citizen, partner, dependents, tenure, phone_service,
                               paperless_billing, monthly_charges, total_charges, multiple_lines,
                               internet_service, online_security, online_backup, device_protection,
                               tech_support, streaming_tv, streaming_movies, contract, payment_method)

        risk_pct = predict_risk(row)

        if risk_pct >= 60:
            risk_level = "🔴 High Risk"
        elif risk_pct >= 30:
            risk_level = "🟡 Medium Risk"
        else:
            risk_level = "🟢 Low Risk"

        top_metric_col1, top_metric_col2 = st.columns([1, 2])
        with top_metric_col1:
            st.metric("Churn Risk", f"{risk_pct:.1f}%", risk_level)
        with top_metric_col2:
            st.progress(min(int(risk_pct), 100))

        tab1, tab2, tab3, tab4 = st.tabs([
            "📋 Risk Factors", "🔄 What-If Simulator", "📍 Customer Comparison", "💰 Cost-Benefit"
        ])

        # ---------- TAB 1: Risk Factors ----------
        with tab1:
            st.subheader("Key Risk Factors")
            factors = []
            if contract == "Month-to-month":
                factors.append("⚠️ Month-to-month contract (highest churn risk category)")
            if tenure < 12:
                factors.append("⚠️ Low tenure — newer customers churn more often")
            if monthly_charges > 80:
                factors.append("⚠️ High monthly charges")
            if internet_service == "Fiber optic":
                factors.append("⚠️ Fiber optic customers show higher churn in this dataset")
            if online_security == "No" and internet_service != "No":
                factors.append("⚠️ No online security add-on")
            if not factors:
                factors.append("✅ No major risk factors detected — profile matches typical loyal customers")
            for f in factors:
                st.write(f)

            if risk_pct >= 60:
                st.error("💡 Recommendation: High risk — consider a retention offer (discount, contract upgrade incentive, or added service).")
            elif risk_pct >= 30:
                st.warning("💡 Recommendation: Moderate risk — proactive check-in or loyalty incentive may help.")
            else:
                st.success("💡 This customer profile shows low churn risk.")

        # ---------- TAB 2: What-If Simulator ----------
        with tab2:
            st.subheader("See how specific changes could affect this customer's churn risk:")

            scenarios = {
                "Switch to Two-Year Contract": {"contract": "Two year"},
                "Switch to One-Year Contract": {"contract": "One year"},
                "Add Online Security": {"online_security": "Yes"},
                "Add Tech Support": {"tech_support": "Yes"},
                "Switch Payment to Bank Transfer (Automatic)": {"payment_method": "Bank transfer (automatic)"},
            }
            scenario_results = {"Current Profile": risk_pct}
            base_kwargs = dict(
                gender=gender, senior_citizen=senior_citizen, partner=partner, dependents=dependents,
                tenure=tenure, phone_service=phone_service, paperless_billing=paperless_billing,
                monthly_charges=monthly_charges, total_charges=total_charges,
                multiple_lines=multiple_lines, internet_service=internet_service,
                online_security=online_security, online_backup=online_backup,
                device_protection=device_protection, tech_support=tech_support,
                streaming_tv=streaming_tv, streaming_movies=streaming_movies,
                contract=contract, payment_method=payment_method
            )
            for scenario_name, changes in scenarios.items():
                modified = dict(base_kwargs)
                modified.update(changes)
                sim_row = build_input_row(**modified)
                scenario_results[scenario_name] = predict_risk(sim_row)

            results_df = pd.DataFrame(list(scenario_results.items()), columns=["Scenario", "Churn Risk (%)"])
            results_df["Change"] = results_df["Churn Risk (%)"] - risk_pct

            fig2, ax2 = plt.subplots(figsize=(8, 4))
            bar_colors = ['#888780'] + ['#63A375' if v < 0 else '#D85A30' for v in results_df["Change"][1:]]
            ax2.barh(results_df["Scenario"][::-1], results_df["Churn Risk (%)"][::-1], color=bar_colors[::-1])
            ax2.set_xlabel("Predicted Churn Risk (%)")
            ax2.axvline(x=risk_pct, color='black', linestyle='--', linewidth=1, label='Current Risk')
            ax2.legend()
            plt.tight_layout()
            st.pyplot(fig2)

            st.dataframe(results_df.style.format({"Churn Risk (%)": "{:.1f}", "Change": "{:+.1f}"}), width='stretch')

        # ---------- TAB 3: Customer Comparison ----------
        with tab3:
            st.subheader("How this customer compares to the overall customer base:")

            def plot_distribution(ax, data, customer_value, title, xlabel):
                ax.hist(data, bins=30, color='#B8C4D9', edgecolor='white')
                ax.axvline(customer_value, color='#D85A30', linewidth=2.5, label='This Customer')
                percentile = (data < customer_value).mean() * 100
                ax.set_title(f"{title}\n({percentile:.0f}th percentile)", fontsize=10)
                ax.set_xlabel(xlabel, fontsize=9)
                ax.legend(fontsize=8)

            fig3, axes = plt.subplots(1, 3, figsize=(13, 3.5))
            plot_distribution(axes[0], comparison_data["tenure"], tenure, "Tenure", "Months")
            plot_distribution(axes[1], comparison_data["MonthlyCharges"], monthly_charges, "Monthly Charges", "$")
            plot_distribution(axes[2], comparison_data["risk_scores"], risk_pct, "Churn Risk", "%")
            plt.tight_layout()
            st.pyplot(fig3)

        # ---------- TAB 4: Cost-Benefit ----------
        with tab4:
            st.subheader("Retention Cost-Benefit Estimate")
            st.write("A simple business case for whether a retention offer is worth it for this customer:")

            avg_remaining_months = 24
            estimated_ltv = monthly_charges * avg_remaining_months
            retention_offer_cost = monthly_charges * 2
            expected_value_saved = (risk_pct / 100) * estimated_ltv
            net_expected_value = expected_value_saved - retention_offer_cost

            cost_col1, cost_col2, cost_col3 = st.columns(3)
            cost_col1.metric("Est. Customer Value (24mo)", f"${estimated_ltv:,.0f}")
            cost_col2.metric("Est. Retention Offer Cost", f"${retention_offer_cost:,.0f}")
            cost_col3.metric("Expected Value of Action", f"${net_expected_value:,.0f}",
                              delta=("Worth it" if net_expected_value > 0 else "Not worth it"))

            if net_expected_value > 0:
                st.success(f"💡 Spending up to ${retention_offer_cost:,.0f} on a retention offer is likely a good investment (expected net gain: ${net_expected_value:,.0f}).")
            else:
                st.info("💡 A costly retention offer may not be worth it here. Consider a lighter-touch approach instead (e.g., a check-in email).")

            st.caption("Note: Simplified estimates for illustration — assumes 24-month average retained lifetime and a retention offer cost of ~2 months' charges.")
    else:
        st.info("👈 Fill in the customer profile in the sidebar and click **Predict Churn Risk** to see results here.")


# ============================================================
# PAGE: BATCH PREDICTION
# ============================================================
elif page == "📁 Batch Prediction":
    st.title("Batch Prediction")
    st.write("Upload a CSV of multiple customers to get churn risk scores for all of them at once.")

    with st.expander("ℹ️ Required CSV format"):
        st.write("Your CSV must have these exact column names:")
        st.code(", ".join([
            "gender", "SeniorCitizen", "Partner", "Dependents", "tenure", "PhoneService",
            "PaperlessBilling", "MonthlyCharges", "TotalCharges", "MultipleLines",
            "InternetService", "OnlineSecurity", "OnlineBackup", "DeviceProtection",
            "TechSupport", "StreamingTV", "StreamingMovies", "Contract", "PaymentMethod"
        ]))

    uploaded_csv = st.file_uploader("Upload customer CSV", type=["csv"])

    if uploaded_csv is not None:
        batch_df = pd.read_csv(uploaded_csv, encoding='utf-8-sig', sep=None, engine='python')
        batch_df.columns = batch_df.columns.str.strip()

        try:
            processed_rows = []
            for _, r in batch_df.iterrows():
                row = build_input_row(
                    r["gender"], r["SeniorCitizen"], r["Partner"], r["Dependents"],
                    r["tenure"], r["PhoneService"], r["PaperlessBilling"],
                    r["MonthlyCharges"], r["TotalCharges"], r["MultipleLines"],
                    r["InternetService"], r["OnlineSecurity"], r["OnlineBackup"],
                    r["DeviceProtection"], r["TechSupport"], r["StreamingTV"],
                    r["StreamingMovies"], r["Contract"], r["PaymentMethod"]
                )
                processed_rows.append(row)

            batch_input = pd.DataFrame(processed_rows).reindex(columns=columns, fill_value=0)
            batch_probs = model.predict_proba(batch_input)[:, 1] * 100

            results = batch_df.copy()
            results["Churn Risk (%)"] = batch_probs.round(1)
            results["Risk Level"] = pd.cut(
                batch_probs, bins=[-1, 30, 60, 101],
                labels=["🟢 Low", "🟡 Medium", "🔴 High"]
            )
            results = results.sort_values("Churn Risk (%)", ascending=False)

            st.success(f"Processed {len(results)} customers.")

            col_a, col_b, col_c = st.columns(3)
            col_a.metric("High Risk", (results["Risk Level"] == "🔴 High").sum())
            col_b.metric("Medium Risk", (results["Risk Level"] == "🟡 Medium").sum())
            col_c.metric("Low Risk", (results["Risk Level"] == "🟢 Low").sum())

            st.dataframe(results, width='stretch')

            csv_download = results.to_csv(index=False).encode('utf-8')
            st.download_button("⬇️ Download Results as CSV", csv_download, "churn_risk_results.csv", "text/csv")

        except KeyError as e:
            st.error(f"Missing expected column in your CSV: {e}. Please check the required format above.")
        except Exception as e:
            st.error(f"Error processing file: {e}")


# ============================================================
# PAGE: MODEL INSIGHTS
# ============================================================
elif page == "📊 Model Insights":
    st.title("Model Insights")
    st.write("What drives churn across all customers in the dataset:")

    top_features = feature_importance.head(10)

    fig, ax = plt.subplots(figsize=(9, 5))
    colors = ['#D85A30' if x > 0 else '#378ADD' for x in top_features.values]
    ax.barh(top_features.index[::-1], top_features.values[::-1], color=colors[::-1])
    ax.set_xlabel("Impact on churn (positive = increases risk, negative = decreases risk)")
    ax.set_title("Top 10 Churn Drivers")
    st.pyplot(fig)