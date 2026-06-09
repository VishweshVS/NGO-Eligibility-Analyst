"""
Streamlit UI — NGO Beneficiary Eligibility Analyzer
Run with: streamlit run ui/app.py
"""

import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import requests
import sys, os

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

API_URL = "http://127.0.0.1:8000"

st.set_page_config(page_title="NGO Eligibility Analyzer", page_icon="🤝", layout="wide")

st.title("🤝 NGO Beneficiary Eligibility Analyzer")
st.caption("AI-powered system to determine beneficiary eligibility for NGO support programs")

menu = st.sidebar.radio("Navigation", [
    "📊 Dashboard / Analytics",
    "📋 View Beneficiaries",
    "➕ Add Beneficiary",
    "🤖 Predict Eligibility",
    "🧠 Train Model",
])

# ─────────────────────────────────────────
# DASHBOARD
# ─────────────────────────────────────────
if menu == "📊 Dashboard / Analytics":
    st.header("📊 Analytics Dashboard")
    try:
        r = requests.get(f"{API_URL}/analytics")
        stats = r.json()

        col1, col2, col3, col4 = st.columns(4)
        col1.metric("Total Applicants", stats["total_applicants"])
        col2.metric("✅ Eligible", stats["eligible"])
        col3.metric("❌ Not Eligible", stats["not_eligible"])
        col4.metric("💰 Avg Income", f"₹{stats['average_income']:,.0f}")

        col5, col6 = st.columns(2)
        col5.metric("👤 Avg Age", f"{stats['average_age']:.1f} yrs")
        col6.metric("♿ Disabled", stats["disability_count"])

        # Charts
        df = pd.DataFrame(requests.get(f"{API_URL}/beneficiaries").json())
        if not df.empty:
            fig, axes = plt.subplots(1, 3, figsize=(14, 4))

            sns.histplot(df["Family Income"], bins=20, ax=axes[0], color="steelblue", kde=True)
            axes[0].set_title("Income Distribution")
            axes[0].set_xlabel("Income (₹)")

            counts = df["Eligibility Status"].value_counts()
            axes[1].pie(counts, labels=counts.index, autopct="%1.1f%%",
                        colors=["#4CAF50", "#F44336"])
            axes[1].set_title("Eligibility Split")

            edu_order = ["No Education", "Primary", "Secondary", "Undergraduate", "Postgraduate"]
            edu_counts = df["Education Level"].value_counts().reindex(edu_order).fillna(0)
            sns.barplot(x=edu_counts.values, y=edu_counts.index, ax=axes[2], palette="Blues_r")
            axes[2].set_title("Education Level Distribution")

            plt.tight_layout()
            st.pyplot(fig)
    except Exception as e:
        st.error(f"Could not connect to API: {e}. Make sure the FastAPI server is running.")

# ─────────────────────────────────────────
# VIEW BENEFICIARIES
# ─────────────────────────────────────────
elif menu == "📋 View Beneficiaries":
    st.header("📋 All Beneficiaries")
    try:
        data = requests.get(f"{API_URL}/beneficiaries").json()
        if data:
            df = pd.DataFrame(data)
            search = st.text_input("🔍 Search by name")
            if search:
                df = df[df["Applicant Name"].str.contains(search, case=False, na=False)]

            status_filter = st.selectbox("Filter by Eligibility", ["All", "Eligible", "Not Eligible"])
            if status_filter != "All":
                df = df[df["Eligibility Status"] == status_filter]

            st.dataframe(df, use_container_width=True)
            st.caption(f"Showing {len(df)} records")
        else:
            st.info("No records found.")
    except Exception as e:
        st.error(f"API Error: {e}")

# ─────────────────────────────────────────
# ADD BENEFICIARY
# ─────────────────────────────────────────
elif menu == "➕ Add Beneficiary":
    st.header("➕ Add New Beneficiary")
    with st.form("add_form"):
        col1, col2 = st.columns(2)
        name = col1.text_input("Applicant Name")
        age  = col2.number_input("Age", 1, 120, 25)
        income  = col1.number_input("Family Income (₹)", 0, 10000000, 150000)
        members = col2.number_input("Family Members", 1, 20, 4)
        employment = col1.selectbox("Employment Status",
                                    ["Unemployed", "Part-Time", "Self-Employed", "Full-Time"])
        education  = col2.selectbox("Education Level",
                                    ["No Education", "Primary", "Secondary", "Undergraduate", "Postgraduate"])
        disability = col1.selectbox("Disability Status", ["No", "Yes"])
        eligibility = col2.selectbox("Eligibility Status (optional)",
                                     ["Unknown", "Eligible", "Not Eligible"])
        submitted = st.form_submit_button("Add Beneficiary")

    if submitted:
        payload = {
            "applicant_name": name, "age": age, "family_income": income,
            "family_members": members, "employment_status": employment,
            "education_level": education, "disability_status": disability,
            "eligibility_status": eligibility
        }
        r = requests.post(f"{API_URL}/beneficiaries", json=payload)
        if r.status_code == 201:
            st.success(f"✅ Beneficiary added with ID: {r.json()['id']}")
        else:
            st.error(f"Error: {r.text}")

# ─────────────────────────────────────────
# PREDICT
# ─────────────────────────────────────────
elif menu == "🤖 Predict Eligibility":
    st.header("🤖 Predict Eligibility")
    st.info("Fill in the applicant's details to get an AI-powered eligibility prediction.")

    with st.form("predict_form"):
        col1, col2 = st.columns(2)
        age     = col1.number_input("Age", 1, 120, 22)
        income  = col2.number_input("Family Income (₹)", 0, 10000000, 120000)
        members = col1.number_input("Family Members", 1, 20, 5)
        employment = col2.selectbox("Employment Status",
                                    ["Unemployed", "Part-Time", "Self-Employed", "Full-Time"])
        education  = col1.selectbox("Education Level",
                                    ["No Education", "Primary", "Secondary", "Undergraduate", "Postgraduate"])
        disability = col2.selectbox("Disability Status", ["No", "Yes"])
        predict_btn = st.form_submit_button("🔮 Predict")

    if predict_btn:
        payload = {
            "age": age, "family_income": income, "family_members": members,
            "employment_status": employment, "education_level": education,
            "disability_status": disability
        }
        try:
            r = requests.post(f"{API_URL}/predict", json=payload)
            if r.status_code == 200:
                result = r.json()
                if result["prediction"] == "Eligible":
                    st.success(f"✅ Prediction: **{result['prediction']}**")
                else:
                    st.error(f"❌ Prediction: **{result['prediction']}**")
                st.metric("Confidence", result["confidence_percent"])
            elif r.status_code == 400:
                st.warning("⚠️ Model not trained yet. Please go to 'Train Model' first.")
            else:
                st.error(f"Error: {r.text}")
        except Exception as e:
            st.error(f"API Error: {e}")

# ─────────────────────────────────────────
# TRAIN MODEL
# ─────────────────────────────────────────
elif menu == "🧠 Train Model":
    st.header("🧠 Train the ML Model")
    st.info("""
    This will train both a **Decision Tree** and a **Random Forest** classifier on the current dataset.
    The best-performing model will be saved for predictions.
    """)

    if st.button("🚀 Start Training"):
        with st.spinner("Training models... please wait"):
            try:
                r = requests.post(f"{API_URL}/train")
                if r.status_code == 200:
                    result = r.json()
                    st.success(f"✅ Training complete! Best model: **{result['best_model']}**")

                    col1, col2, col3 = st.columns(3)
                    col1.metric("Accuracy",  f"{result['accuracy']*100:.1f}%")
                    col2.metric("Precision", f"{result['precision']*100:.1f}%")
                    col3.metric("Recall",    f"{result['recall']*100:.1f}%")

                    st.subheader("Model Comparison")
                    rows = []
                    for model_name, metrics in result["all_models"].items():
                        rows.append({
                            "Model": model_name,
                            "Accuracy": f"{metrics['accuracy']*100:.1f}%",
                            "Precision": f"{metrics['precision']*100:.1f}%",
                            "Recall": f"{metrics['recall']*100:.1f}%"
                        })
                    st.table(pd.DataFrame(rows))

                    if os.path.exists("outputs/confusion_matrices.png"):
                        st.image("outputs/confusion_matrices.png", caption="Confusion Matrices")
                else:
                    st.error(f"Training failed: {r.text}")
            except Exception as e:
                st.error(f"API Error: {e}")
