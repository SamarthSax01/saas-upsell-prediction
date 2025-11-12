import streamlit as st
import pandas as pd
import joblib

# Load model and encoder
model = joblib.load("upsell_model.pkl")
encoder = joblib.load("encoder.pkl")

st.title("📈 SaaS Customer Upsell Prediction System")
st.write("Predict which customers are likely to upgrade to premium plans.")

usage_hours = st.number_input("Usage hours per month", 0, 500)
last_login_days = st.number_input("Days since last login", 0, 60)
support_tickets = st.number_input("Support tickets raised", 0, 10)
subscription_length = st.number_input("Subscription length (months)", 0, 60)
plan_type = st.selectbox("Current Plan Type", ["Basic", "Pro"])

if st.button("Predict Upsell Probability"):
    plan_encoded = encoder.transform([plan_type])[0]
    df = pd.DataFrame([[usage_hours, last_login_days, support_tickets, subscription_length, plan_encoded]],
                      columns=["usage_hours","last_login_days","support_tickets","subscription_length","plan_type"])
    pred = model.predict_proba(df)[0][1]
    st.metric("Upsell Probability", f"{pred*100:.2f}%")

    if pred > 0.6:
        st.success("🚀 High potential for upsell! Target this customer.")
    else:
        st.warning("📉 Low upsell probability.")
