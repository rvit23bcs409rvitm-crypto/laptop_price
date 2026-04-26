import streamlit as st
import pickle
import numpy as np

# 1. Load the saved model
model = pickle.load(open("diabetes_model.pkl", "rb"))

st.set_page_config(page_title="Diabetes Predictor", layout="centered")
st.title("Diabetes Prediction System")
st.write("Enter the patient's clinical data below:")

# 2. Input Fields (Matching your dataset columns)
col1, col2 = st.columns(2)

with col1:
    pregnancies = st.number_input("Pregnancies", min_value=0, step=1)
    glucose = st.number_input("Glucose Level", min_value=0)
    blood_pressure = st.number_input("Blood Pressure", min_value=0)
    skin_thickness = st.number_input("Skin Thickness", min_value=0)

with col2:
    insulin = st.number_input("Insulin Level", min_value=0)
    bmi = st.number_input("BMI (Body Mass Index)", min_value=0.0, format="%.1f")
    dpf = st.number_input("Diabetes Pedigree Function", min_value=0.0, format="%.3f")
    age = st.number_input("Age", min_value=1, step=1)

# 3. Prediction Logic
if st.button("Check Result"):
    # Arrange features in the exact order they were trained
    features = np.array([[pregnancies, glucose, blood_pressure, skin_thickness, 
                          insulin, bmi, dpf, age]])
    
    prediction = model.predict(features)
    
    if prediction[0] == 1:
        st.error("The model predicts: **The patient is likely to have Diabetes.**")
    else:
        st.success("The model predicts: **The patient is unlikely to have Diabetes.**")