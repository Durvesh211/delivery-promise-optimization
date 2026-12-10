import math
import requests
from pathlib import Path
import pandas as pd
import os
import streamlit as st


API_URL = os.getenv(
    "API_URL",
    "https://delivery-promise-optimization.onrender.com"
)
PROJECT_ROOT = Path(__file__).resolve().parent
SELLER_FILE = PROJECT_ROOT / "data" / "raw" / "olist_sellers_dataset.csv"


@st.cache_data
def load_sellers():
    sellers = pd.read_csv(SELLER_FILE)
    sellers["seller_id"] = sellers["seller_id"].astype(str)
    return sorted(sellers["seller_id"].unique().tolist())


sellers = load_sellers()

st.set_page_config(
    page_title="Delivery Promise Optimizer",
    page_icon="📦",
    layout="wide"
)

st.title(" Intelligent Delivery Promise Optimizer")
st.write(
    "Predict order delivery duration and generate "
    "reliable customer-facing delivery promises."
)

# API health check
with st.sidebar:
    st.header("Backend Status")

    if st.button("Check API Health"):
        try:
            response = requests.get(
                f"{API_URL}/health",
                timeout=5
            )
            response.raise_for_status()
            st.success("API is connected.")
        except requests.RequestException:
            st.error("Cannot connect to FastAPI. Start the backend first.")

st.divider()

st.subheader("Enter Order Details")

with st.form("prediction_form"):

    col1, col2 = st.columns(2)

    with col1:
        st.markdown("#### Seller and Product Information")

        try:
            seller_options = load_sellers()

            seller_id = st.selectbox(
                "Search and select Seller ID",
                options=seller_options,
                index=None,
                placeholder="Type to search for a Seller ID...",
                help="Start typing to filter available sellers."
            )

        except FileNotFoundError:
            st.error(f"Seller dataset not found: {SELLER_FILE}")
            st.stop()

        total_items = st.number_input(
            "Total Items", min_value=1, value=2
        )

        unique_products = st.number_input(
            "Unique Products",
            min_value=1,
            max_value=int(total_items),
            value=2
        )

        unique_categories = st.number_input(
            "Unique Categories",
            min_value=1,
            max_value=int(unique_products),
            value=1
        )

        total_weight_g = st.number_input(
            "Total Weight (g)", min_value=0.0, value=1800.0
        )

        max_weight_g = st.number_input(
            "Maximum Product Weight (g)",
            min_value=0.0,
            value=1000.0
        )

    with col2:
        st.markdown("#### Product Dimensions and Distance")

        max_length_cm = st.number_input(
            "Maximum Length (cm)", min_value=0.0, value=30.0
        )

        max_height_cm = st.number_input(
            "Maximum Height (cm)", min_value=0.0, value=18.0
        )

        max_width_cm = st.number_input(
            "Maximum Width (cm)", min_value=0.0, value=20.0
        )

        shipping_distance_km = st.number_input(
            "Shipping Distance (km)",
            min_value=0.0,
            value=850.0
        )

    st.markdown("#### Purchase Information")

    time_col, month_col, weekday_col = st.columns(3)

    with time_col:
        purchase_hour = st.slider(
            "Purchase Hour", 0, 23
        )

    with month_col:
        purchase_month = st.selectbox(
            "Purchase Month",
            list(range(1, 13)),
            index=0
        )

    with weekday_col:
        weekday_names = [
            "Monday", "Tuesday", "Wednesday",
            "Thursday", "Friday", "Saturday", "Sunday"
        ]

        purchase_weekday = st.selectbox(
            "Purchase Weekday",
            options=list(range(7)),
            format_func=lambda x: weekday_names[x],
            index=2
        )

    submitted = st.form_submit_button(
        "Predict Delivery Promise",
        use_container_width=True
    )


if submitted:

    if not seller_id:
        st.error("Please select a Seller ID.")

    else:
        # Generate cyclical time features
        hour_sin = math.sin(2 * math.pi * purchase_hour / 24)
        hour_cos = math.cos(2 * math.pi * purchase_hour / 24)

        weekday_sin = math.sin(2 * math.pi * purchase_weekday / 7)
        weekday_cos = math.cos(2 * math.pi * purchase_weekday / 7)

        is_weekend = int(purchase_weekday >= 5)

        # Prepare model input
        payload = {
            "seller_id": seller_id.strip(),
            "total_items": int(total_items),
            "unique_products": int(unique_products),
            "total_weight_g": total_weight_g,
            "max_weight_g": max_weight_g,
            "max_length_cm": max_length_cm,
            "max_height_cm": max_height_cm,
            "max_width_cm": max_width_cm,
            "unique_categories": int(unique_categories),
            "shipping_distance_km": shipping_distance_km,
            "purchase_hour": purchase_hour,
            "purchase_month": purchase_month,
            "purchase_weekday": purchase_weekday,
            "is_weekend": is_weekend,
            "hour_sin": hour_sin,
            "hour_cos": hour_cos,
            "weekday_sin": weekday_sin,
            "weekday_cos": weekday_cos
        }

        try:
            with st.spinner("Generating delivery predictions..."):

                response = requests.post(
                    f"{API_URL}/predict",
                    json=payload,
                    timeout=30
                )

                response.raise_for_status()
                result = response.json()

            st.success("Delivery prediction generated successfully!")

            st.subheader("Prediction Results")

            metric1, metric2, metric3 = st.columns(3)

            metric1.metric(
                "MAE Estimate",
                f"{result['mae_estimate_days']:.2f} days"
            )

            metric2.metric(
                "Calibrated P90",
                f"{result['calibrated_p90_days']:.2f} days"
            )

            metric3.metric(
                "Delivery Promise",
                f"{result['promised_delivery_days']} days"
            )

            st.info(
                f"Recommended customer-facing promise: "
                f"{result['promised_delivery_days']} days."
            )

            with st.expander("View complete model output"):
                st.json(result)

        except requests.exceptions.ConnectionError:
            st.error("FastAPI is not running. Start the backend first.")

        except requests.exceptions.RequestException as error:
            st.error(f"Prediction request failed: {error}")
