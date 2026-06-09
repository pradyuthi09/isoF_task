import streamlit as st
import joblib
import numpy as np

# Load Model
model = joblib.load("heart_model.pkl")

# Page Config
st.set_page_config(
    page_title="Heart Disease Predictor",
    page_icon="❤️",
    layout="wide"
)

# Header
st.title("❤️ Heart Disease Prediction System")
st.markdown(
    "Predict the likelihood of heart disease using Machine Learning."
)

# Sidebar Inputs
st.sidebar.header("Patient Information")

age = st.sidebar.slider("Age", 20, 80, 45)

sex = st.sidebar.selectbox(
    "Gender",
    ["Female", "Male"]
)

sex = 1 if sex == "Male" else 0

cp = st.sidebar.selectbox(
    "Chest Pain Type",
    [0, 1, 2, 3]
)

trestbps = st.sidebar.slider(
    "Resting Blood Pressure",
    80,
    250,
    120
)

chol = st.sidebar.slider(
    "Cholesterol",
    100,
    600,
    200
)

fbs = st.sidebar.selectbox(
    "Fasting Blood Sugar > 120",
    [0, 1]
)

restecg = st.sidebar.selectbox(
    "Rest ECG",
    [0, 1, 2]
)

thalach = st.sidebar.slider(
    "Maximum Heart Rate",
    60,
    250,
    150
)

exang = st.sidebar.selectbox(
    "Exercise Induced Angina",
    [0, 1]
)

oldpeak = st.sidebar.slider(
    "Old Peak",
    0.0,
    10.0,
    1.0
)

slope = st.sidebar.selectbox(
    "Slope",
    [0, 1, 2]
)

ca = st.sidebar.selectbox(
    "Major Vessels",
    [0, 1, 2, 3, 4]
)

thal = st.sidebar.selectbox(
    "Thal",
    [0, 1, 2, 3]
)

# Main Area
col1, col2 = st.columns(2)

with col1:
    st.subheader("Patient Summary")
    st.write(f"**Age:** {age}")
    st.write(f"**Gender:** {'Male' if sex==1 else 'Female'}")
    st.write(f"**Blood Pressure:** {trestbps}")
    st.write(f"**Cholesterol:** {chol}")

with col2:
    st.subheader("Prediction")
    
    if st.button("Predict Heart Disease"):

        features = np.array([[
            age, sex, cp, trestbps, chol,
            fbs, restecg, thalach,
            exang, oldpeak, slope,
            ca, thal
        ]])

        prediction = model.predict(features)
        probability = model.predict_proba(features)

        risk = probability[0][1] * 100

        st.progress(int(risk))

        if prediction[0] == 1:
            st.error(
                f"High Risk of Heart Disease ({risk:.2f}%)"
            )
        else:
            st.success(
                f"Low Risk of Heart Disease ({100-risk:.2f}%)"
            )

        st.metric(
            label="Risk Score",
            value=f"{risk:.2f}%"
        )

# Health Tips
st.markdown("---")

st.subheader("💡 Heart Health Tips")

st.info("""
• Exercise regularly

• Reduce cholesterol intake

• Avoid smoking

• Maintain healthy weight

• Monitor blood pressure

• Get regular medical checkups
""")