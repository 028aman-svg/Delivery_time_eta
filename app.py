import joblib
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Food Delivery Time Predictor", page_icon="🛵")


@st.cache_resource 
def load_artifacts():
    return joblib.load("xgb_best.pkl"), joblib.load("standard_scaler.pkl")


model, scaler = load_artifacts()

st.title("🛵 Food Delivery Time Predictor")
st.caption("XGBoost regression model · test R² 0.83 · RMSE 3.9 min")

traffic_map = {"Low": 0, "Medium": 1, "High": 2, "Jam": 3}
left, right = st.columns(2)
with left:
    age = st.slider("Delivery partner age", 18, 40, 30)
    rating = st.slider("Delivery partner rating", 1.0, 5.0, 4.6, 0.1)
    distance = st.slider("Distance (km, straight line)", 1.0, 21.0, 9.0, 0.5)
    hour = st.slider("Order hour (24h)", 0, 23, 19)
    condition = st.selectbox("Vehicle condition (dataset code)", [0, 1, 2, 3], index=1)
    deliveries = st.selectbox("Multiple deliveries", [0, 1, 2, 3], index=1)
with right:
    traffic = st.selectbox("Traffic", list(traffic_map), index=1)
    weather = st.selectbox("Weather", ["Sunny", "Cloudy", "Fog", "Stormy", "Sandstorms", "Windy"])
    order = st.selectbox("Order type", ["Meal", "Snack", "Drinks", "Buffet"])
    vehicle = st.selectbox("Vehicle", ["motorcycle", "scooter", "electric_scooter", "bicycle"])
    city = st.selectbox("City type", ["Metropolitan", "Urban", "Semi-Urban"])
    festival = st.radio("Festival day?", ["No", "Yes"], horizontal=True)

if st.button("Predict delivery time", type="primary"):
    # Start every column at 0, in the exact order used during training
    row = pd.DataFrame(0.0, index=[0], columns=scaler.feature_names_in_)
    row["Delivery_person_Age"] = age
    row["Delivery_person_Ratings"] = rating
    row["distance_km"] = distance
    row["order_hour"] = hour
    row["Road_traffic_density"] = traffic_map[traffic]
    row["Vehicle_condition"] = condition
    row["multiple_deliveries"] = deliveries

    # One-hot columns. Dropped baselines (Buffet, bicycle, Cloudy, etc.) stay all zeros
    for col in (
        f"Type_of_order_{order}",
        f"Type_of_vehicle_{vehicle}",
        f"Weatherconditions_{weather}",
        f"City_{city}",
        f"Festival_{festival}",
    ):
        if col in row.columns:
            row[col] = 1

    minutes = model.predict(scaler.transform(row))[0]
    st.metric("Estimated delivery time", f"{minutes:.0f} min")
