
import streamlit as st
import pandas as pd
import joblib
from pathlib import Path

st.set_page_config(
    page_title="Titanic Survival Prediction",
    page_icon="🚢"
)

MODEL_PATH = Path(__file__).resolve().with_name("titanic_model.pkl")

@st.cache_resource
def load_model():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Model file not found: {MODEL_PATH}. Run Train_model.py first."
        )
    return joblib.load(MODEL_PATH)

model = load_model()

st.title("🚢 Titanic Survival Prediction System")
st.write("Enter passenger details to predict survival.")

# User inputs
pclass = st.selectbox(
    "Passenger Class",
    [1, 2, 3]
)

sex = st.selectbox(
    "Gender",
    ["male", "female"]
)

age = st.slider(
    "Age",
    1, 80, 25
)

sibsp = st.number_input(
    "Number of Siblings/Spouses",
    min_value=0,
    max_value=10,
    value=0
)

parch = st.number_input(
    "Number of Parents/Children",
    min_value=0,
    max_value=10,
    value=0
)

fare = st.number_input(
    "Ticket Fare",
    min_value=0.0,
    max_value=600.0,
    value=32.0
)

embarked = st.selectbox(
    "Port of Embarkation",
    ["S", "C", "Q"]
)

# Prediction
if st.button("Predict Survival"):

    input_data = pd.DataFrame([{
        "pclass": pclass,
        "sex": sex,
        "age": age,
        "sibsp": sibsp,
        "parch": parch,
        "fare": fare,
        "embarked": embarked
    }])

    prediction = model.predict(input_data)[0]
    probability = model.predict_proba(input_data)[0][1]

    if prediction == 1:
        st.success("Prediction: Passenger Survived")
    else:
        st.error("Prediction: Passenger Did Not Survive")

    st.write(
        "Predicted probability of survival:",
        f"{probability * 100:.2f}%"
    )
