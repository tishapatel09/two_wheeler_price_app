import streamlit as st
import pandas as pd
import joblib
import numpy as np

st.title("Two-Wheeler Price Prediction")

@st.cache_resource
def load_model():
    model = joblib.load("two_wheeler_model.pkl")
    return model

# Load model safely
try:
    model = load_model()
except FileNotFoundError:
    st.error("Model file not found! Please train the model first.")
    st.stop()

st.subheader("Enter Two-Wheeler Details")

with st.form("price_form"):

    age_years = st.number_input(
        "Age (Years)", 1, 12, 3
    )

    km_driven = st.number_input(
        "Kilometers Driven", 0, 90000, 15000, step=500
    )

    engine_cc = st.selectbox(
        "Engine CC", [100, 110, 125, 150, 200, 350]
    )

    owners = st.radio(
        "Number of Owners", [1, 2, 3]
    )

    submit = st.form_submit_button("Estimate price")

if submit:

    # Validate input
    if age_years > 5 and km_driven < 5000:
        st.error("For a vehicle older than 5 years, kilometers driven must be at least 5,000.")

    else:
        input_data = pd.DataFrame({
            "age_years": [age_years],
            "km_driven": [km_driven],
            "engine_cc": [engine_cc],
            "owners": [owners]
        })

        prediction = model.predict(input_data)

        estimated_price = round(prediction[0] / 100) * 100

        st.success(f"Estimated price: Rs {estimated_price:,.0f}")

        tree_predictions = []

for tree in model.estimators_:
    tree_price = tree.predict(input_data.to_numpy())[0]
    tree_predictions.append(tree_price)

lower_range = np.percentile(tree_predictions, 10)
upper_range = np.percentile(tree_predictions, 90)

st.info(
    f"Likely price range: Rs {lower_range:,.0f} - Rs {upper_range:,.0f}"
)