import streamlit as st
import pickle
import sklearn
import pandas as pd
import numpy as np

st.set_page_config(
    page_title="Smart Energy Load Risk Prediction",
    page_icon="⚡",
    layout="centered"
)
st.markdown("""
<style>
/* Main background */
.stApp {
    background-color: #B2BEB5;
}

/* Card style */
.card {
    background-color: GREY;
    padding: 25px;
    border-radius: 12px;
    box-shadow: 0px 4px 12px rgba(0,0,0,0.08);
    margin-bottom: 20px;
}

/* Result styles */
.result-high {
    background-color: #B2BEB5;
    padding: 20px;
    border-radius: 10px;
    border-left: 6px solid #e74c3c;
}

.result-normal {
    background-color: #B2BEB5;
    padding: 20px;
    border-radius: 10px;
    border-left: 6px solid #2ecc71;
}
</style>
""", unsafe_allow_html=True)

st.title("⚡ Smart Energy Load Risk Prediction")
st.write("Predict whether an energy consumer is at **High Load Risk** or **Normal Load Risk**.")

# -----------------------------
# Load Pickle Model
# -----------------------------
@st.cache_resource
def load_model():
    with open("knn_model.pkl", "rb") as file:
        model= pickle.load(file)
    return model

model = load_model()

st.markdown('<div class="card">', unsafe_allow_html=True)
st.subheader("📊 Enter Energy Consumption Details")

avg_daily_consumption = st.number_input(
    "Average Daily Consumption (kWh)", 0.0, 30.0, 10.0
)

peak_hour_usage = st.number_input(
    "Peak Hour Usage (kWh)", 0.0, 15.0, 5.0
)

off_peak_usage = st.number_input(
    "Off-Peak Usage (kWh)", 0.0, 20.0, 5.0
)

monthly_variance = st.number_input(
    "Monthly Consumption Variance", 0.0, 10.0, 1.0
)

appliance_density = st.number_input(
    "Appliance Density", 1, 20, 5
)

solar_dependency = st.number_input(
    "Solar Dependency (%)", 0.0, 100.0, 20.0
)

building_area = st.number_input(
    "Building Area (sq.ft)", 100.0, 6000.0, 1200.0
)

insulation_score = st.number_input(
    "Insulation Score", 1.0, 10.0, 5.0
)

occupancy_rate = st.number_input(
    "Occupancy Rate", 1, 10, 4
)

weather_index = st.number_input(
    "Weather Index", 0.0, 1.0, 0.3
)

predict = st.button("🔍 Predict Load Risk", use_container_width=True)
st.markdown('</div>', unsafe_allow_html=True)

# -----------------------------
# Prediction Output
# -----------------------------
if predict:
    input_data = np.array([[
        avg_daily_consumption,
        peak_hour_usage,
        off_peak_usage,
        monthly_variance,
        appliance_density,
        solar_dependency,
        building_area,
        insulation_score,
        occupancy_rate,
        weather_index
    ]])

    prediction = model.predict(input_data)[0]

    if prediction == 1:
        st.markdown("""
        <div class="result-high">
            <h3>⚠️ High Load Risk</h3>
            <p>
            The energy consumption pattern indicates a <b>high risk of load stress</b>.
            Preventive load management is recommended.
            </p>
        </div>
        """, unsafe_allow_html=True)
    else:
        st.markdown("""
        <div class="result-normal">
            <h3>✅ Normal Load Risk</h3>
            <p>
            The energy consumption is within <b>safe operational limits</b>.
            No immediate action is required.
            </p>
        </div>
        """, unsafe_allow_html=True)