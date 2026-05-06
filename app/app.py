import streamlit as st
import numpy as np
import joblib

# Page settings
st.set_page_config(
    page_title="Diabetes Prediction System",
    page_icon="🩺",
    layout="centered"
)

# Load model and scaler
model = joblib.load("models/diabetes_model.pkl")
scaler = joblib.load("models/scaler.pkl")

# Title
st.title("🩺 Diabetes Prediction System")

st.write("Enter patient medical details to predict diabetes risk.")

# Model info
st.info("""
Model Used: Logistic Regression

Features Used:
- Pregnancies
- Glucose
- Blood Pressure
- Skin Thickness
- Insulin
- BMI
- Diabetes Pedigree Function
- Age
""")

# Inputs
pregnancies = st.number_input("Pregnancies", min_value=0.0)
glucose = st.number_input("Glucose", min_value=0.0)
blood_pressure = st.number_input("Blood Pressure", min_value=0.0)
skin_thickness = st.number_input("Skin Thickness", min_value=0.0)
insulin = st.number_input("Insulin", min_value=0.0)
bmi = st.number_input("BMI", min_value=0.0)
dpf = st.number_input("Diabetes Pedigree Function", min_value=0.0)
age = st.number_input("Age", min_value=0.0)

# Prediction
if st.button("Predict Risk"):

    input_data = np.array([[
        pregnancies,
        glucose,
        blood_pressure,
        skin_thickness,
        insulin,
        bmi,
        dpf,
        age
    ]])

    # Scale input
    input_data = scaler.transform(input_data)

    # Prediction
    prediction = model.predict(input_data)

    # Probability
    probability = model.predict_proba(input_data)[0][1]

    risk = round(probability * 100, 2)

    st.subheader(f"Risk Score: {risk}%")

    # Result
    if risk < 30:
        st.success("🟢 Low Risk of Diabetes")

    elif risk < 70:
        st.warning("🟡 Medium Risk of Diabetes")

    else:
        st.error("🔴 High Risk of Diabetes")