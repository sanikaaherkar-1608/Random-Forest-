import streamlit as st
import pandas as pd
import joblib
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np

# ---------------- LOAD MODEL ----------------
model = joblib.load("model.joblib")
preprocessor = joblib.load("preprocessor.joblib")

st.title("Travel Package Prediction App")
st.write("Enter customer details below:")

# ---------------- USER INPUTS ----------------

Age = st.number_input("Age", 18, 100, 30)

TypeofContact = st.selectbox(
    "Type of Contact",
    ["Self Enquiry", "Company Invited"]
)

CityTier = st.selectbox("City Tier", [1, 2, 3])

DurationOfPitch = st.number_input("Duration Of Pitch", 0, 60, 10)

Occupation = st.selectbox(
    "Occupation",
    ["Salaried", "Small Business", "Large Business", "Free Lancer"]
)

Gender = st.selectbox("Gender", ["Male", "Female"])

NumberOfFollowups = st.number_input("Number Of Followups", 0, 10, 2)

ProductPitched = st.selectbox(
    "Product Pitched",
    ["Basic", "Standard", "Deluxe", "Super Deluxe", "King"]
)

PreferredPropertyStar = st.selectbox(
    "Preferred Property Star",
    [1, 2, 3, 4, 5]
)

MaritalStatus = st.selectbox(
    "Marital Status",
    ["Married", "Divorced", "Single"]
)

NumberOfTrips = st.number_input("Number Of Trips", 0, 20, 2)

Passport = st.selectbox("Passport", [0, 1])

PitchSatisfactionScore = st.slider(
    "Pitch Satisfaction Score",
    1, 5, 3
)

OwnCar = st.selectbox("Own Car", [0, 1])

Designation = st.selectbox(
    "Designation",
    ["Manager", "Executive", "Senior Manager", "AVP", "VP"]
)

MonthlyIncome = st.number_input(
    "Monthly Income",
    1000, 500000, 25000
)

TotalVisiting = st.number_input(
    "Total Visiting",
    1, 20, 2
)

# ---------------- CREATE DATAFRAME ----------------
# ⚠ IMPORTANT: Column order must match training exactly

input_data = pd.DataFrame({
    'Age': [Age],
    'TypeofContact': [TypeofContact],
    'CityTier': [CityTier],
    'DurationOfPitch': [DurationOfPitch],
    'Occupation': [Occupation],
    'Gender': [Gender],
    'NumberOfFollowups': [NumberOfFollowups],
    'ProductPitched': [ProductPitched],
    'PreferredPropertyStar': [PreferredPropertyStar],
    'MaritalStatus': [MaritalStatus],
    'NumberOfTrips': [NumberOfTrips],
    'Passport': [Passport],
    'PitchSatisfactionScore': [PitchSatisfactionScore],
    'OwnCar': [OwnCar],
    'Designation': [Designation],
    'MonthlyIncome': [MonthlyIncome],
    'TotalVisiting': [TotalVisiting]
})

# ---------------- PREDICTION ----------------

if st.button("Predict"):

    transformed_data = preprocessor.transform(input_data)

    prediction = model.predict(transformed_data)
    probability = model.predict_proba(transformed_data)

    st.write("Purchase Probability:",
             round(probability[0][1] * 100, 2), "%")

    if prediction[0] == 1:
        st.success("Customer is likely to Purchase the Travel Package ✅")
    else:
        st.error("Customer is NOT likely to Purchase the Travel Package ❌")