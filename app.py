import streamlit as st
import pandas as pd
import joblib

st.set_page_config(
    page_title="Obesity Prediction",
    page_icon="🩸",
    layout="centered"
)

st.markdown("""
<style>

.stApp {
    background:
        radial-gradient(circle at 50% 15%, rgba(130, 0, 0, 0.35), transparent 45%),
        radial-gradient(circle at 10% 80%, rgba(90, 0, 0, 0.25), transparent 40%),
        linear-gradient(135deg, #050000, #180000, #080000);
    color: white;
}

/* Header */
h1, h2, h3 {
    color: #FFE5E5 !important;
    text-shadow: 0 0 12px rgba(255, 0, 0, 0.4);
}

/* General text */
p, label {
    color: #E8DADA !important;
}

/* Input fields */
div[data-baseweb="input"] {
    background: #1A0808 !important;
    border: 1px solid #7A1515 !important;
    border-radius: 8px !important;
}

/* Dropdowns */
div[data-baseweb="select"] {
    background: #1A0808 !important;
    border: 1px solid #7A1515 !important;
    border-radius: 8px !important;
}

/* Input text */
input {
    color: white !important;
}

/* BMI Card */
.bmi-card {
    background: linear-gradient(135deg, #240000, #400808, #180000);
    border: 1px solid #A00000;
    border-radius: 15px;
    padding: 20px;
    text-align: center;
    box-shadow: 0 0 20px rgba(180, 0, 0, 0.3);
    margin-top: 15px;
    margin-bottom: 15px;
}

/* BMI number */
.bmi-number {
    font-size: 38px;
    font-weight: bold;
    color: #FF4444;
    text-shadow: 0 0 15px rgba(255, 0, 0, 0.5);
}

/* Predict Button */
.stButton > button {
    background: linear-gradient(90deg, #400000, #990000, #400000) !important;
    color: white !important;
    border: 1px solid #CC2222 !important;
    border-radius: 10px !important;
    box-shadow: 0 0 12px rgba(180, 0, 0, 0.3);
    transition: 0.3s;
}

/* Button hover */
.stButton > button:hover {
    background: linear-gradient(90deg, #660000, #CC0000, #660000) !important;
    box-shadow: 0 0 22px rgba(255, 0, 0, 0.5);
}

/* Result card */
.result-card {
    background: linear-gradient(135deg, #250000, #450808, #180000);
    border: 1px solid #CC2222;
    border-radius: 15px;
    padding: 25px;
    text-align: center;
    box-shadow: 0 0 25px rgba(180, 0, 0, 0.4);
    margin-top: 15px;
}

/* Predicted category */
.prediction-text {
    color: #FF4444;
    font-size: 30px;
    font-weight: bold;
    text-shadow: 0 0 15px rgba(255, 0, 0, 0.5);
    padding: 10px;
}

/* Divider */
hr {
    border-color: #700000 !important;
}

/* Sidebar */
section[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #100000, #300000, #080000);
}

</style>
""", unsafe_allow_html=True)

saved_components = joblib.load("model_prod.pkl")

model = saved_components["Model"]
OHE = saved_components["OHE"]
scaler = saved_components["Scaler"]
le = saved_components["LE"]

st.markdown(
    "<h1 style='text-align:center;'>🩸 OBESITY PREDICTION</h1>",
    unsafe_allow_html=True
)

st.markdown(
    "<p style='text-align:center;'>Machine Learning Based Obesity Classification</p>",
    unsafe_allow_html=True
)

st.markdown("---")

st.subheader("Enter Your Details")

col1, col2 = st.columns(2)

with col1:

    age = st.number_input(
        "Age",
        min_value=1,
        max_value=100,
        value=21
    )

    gender = st.selectbox(
        "Gender",
        ["Male", "Female"]
    )

    height = st.number_input(
        "Height (meters)",
        min_value=0.5,
        max_value=2.5,
        value=1.70,
        step=0.01
    )

with col2:

    weight = st.number_input(
        "Weight (kg)",
        min_value=1.0,
        max_value=300.0,
        value=70.0,
        step=0.5
    )

    physical_activity = st.selectbox(
        "Physical Activity Level",
        [1, 2, 3]
    )

bmi = weight / (height ** 2)

st.markdown(
    f"<div class='bmi-card'><h3>YOUR BMI</h3><div class='bmi-number'>{bmi:.2f}</div></div>",
    unsafe_allow_html=True
)

if st.button("🔴 PREDICT OBESITY CATEGORY", use_container_width=True):
    input_data = pd.DataFrame({
        "Gender": [gender],
        "Age": [age],
        "Height": [height],
        "Weight": [weight],
        "BMI": [bmi],
        "PhysicalActivityLevel": [physical_activity]
    })

    gender_encoded = OHE.transform(input_data[["Gender"]])

    gender_df = pd.DataFrame(
        gender_encoded,
        columns=OHE.get_feature_names_out(["Gender"])
    )

    numerical_data = input_data[["Age", "Height", "Weight", "BMI"]]

    scaled_data = scaler.transform(numerical_data)

    scaled_df = pd.DataFrame(
        scaled_data,
        columns=["Age", "Height", "Weight", "BMI"]
    )

    final_data = pd.concat(
        [
            gender_df,
            scaled_df,
            input_data[["PhysicalActivityLevel"]]
        ],
        axis=1
    )

    prediction = model.predict(final_data)

    predicted_category = le.inverse_transform(prediction)[0]

    st.markdown(
        f"<div class='result-card'><h2>🩸 PREDICTION RESULT</h2><div class='prediction-text'>{predicted_category}</div><p>Your predicted obesity category is shown above.</p></div>",
        unsafe_allow_html=True
    )

    st.success("Prediction completed successfully!")

st.markdown("""
<br><br>
<div style="
    text-align:center;
    color:#888888;
    font-size:14px;
    font-family:Times New Roman, sans-serif;
    font-weight:bold;
">
    Made by Shahid Mansuri
</div>
""", unsafe_allow_html=True)