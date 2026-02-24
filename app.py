# streamlit_app.py
# Run with:   streamlit run streamlit_app.py

import streamlit as st
import pandas as pd
import numpy as np
import joblib
import plotly.graph_objects as go

# ─── Page config ───────────────────────────────────────────────────────
st.set_page_config(
    page_title="Sri Lanka Flood Risk Predictor",
    page_icon="🌧️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ─── Load model ────────────────────────────────────────────────────────
@st.cache_resource
def load_model():
    try:
        pipeline = joblib.load('flood_model.pkl')
        return pipeline
    except FileNotFoundError:
        st.error("Model file not found: flood_model.pkl")
        st.stop()
    except Exception as e:
        st.error(f"Error loading model: {e}")
        st.stop()

pipeline = load_model()

# ─── Title & description ───────────────────────────────────────────────
st.title("🌧️ Sri Lanka Flood Risk Score Predictor")
st.markdown("""
This tool estimates the **flood risk score** for a location in Sri Lanka using environmental, geographical and infrastructure features **before** a flood occurs.

**Important**: This is an estimation model — always refer to official sources during actual flood risk situations.
""")

# ─── Sidebar ───────────────────────────────────────────────────────────
st.sidebar.header("About the model")
st.sidebar.markdown("""
- Model: XGBoost Regressor  
- Features used: rainfall, elevation, distance to river, historical floods, land cover, soil type, district, etc.  
- **No post-flood data** is used (no leakage)  
- Saved pipeline: `flood_model.pkl`
""")

st.sidebar.header("Quick usage tips")
st.sidebar.markdown("""
- Fill in as many fields as possible  
- Rainfall fields have the strongest influence  
- District and distance to river are very important  
""")

# ─── Main input form ───────────────────────────────────────────────────
st.subheader("Enter location & environmental data")

col1, col2, col3 = st.columns([2, 2, 1.4])

with col1:
    district = st.selectbox(
        "District",
        options=[
            'Colombo', 'Gampaha', 'Kalutara', 'Kandy', 'Matale', 'Nuwara Eliya',
            'Galle', 'Matara', 'Hambantota', 'Jaffna', 'Mannar', 'Vavuniya',
            'Mullaitivu', 'Kilinochchi', 'Batticaloa', 'Ampara', 'Trincomalee',
            'Kurunegala', 'Puttalam', 'Anuradhapura', 'Polonnaruwa', 'Badulla',
            'Monaragala', 'Ratnapura', 'Kegalle'
        ],
        index=0,
        help="Select the administrative district"
    )

    elevation_m = st.number_input(
        "Elevation (meters above sea level)",
        min_value=0.0, max_value=2500.0, value=50.0, step=1.0
    )

    distance_to_river_m = st.number_input(
        "Distance to nearest river (meters)",
        min_value=0.0, max_value=20000.0, value=1500.0, step=50.0
    )

with col2:
    rainfall_7d_mm = st.number_input(
        "Rainfall in last 7 days (mm)",
        min_value=0.0, max_value=800.0, value=120.0, step=5.0,
        help="Cumulative rainfall over the past week — very important feature"
    )

    monthly_rainfall_mm = st.number_input(
        "Average monthly rainfall (mm)",
        min_value=0.0, max_value=1200.0, value=220.0, step=10.0
    )

    historical_flood_count = st.slider(
        "Historical flood count (past events)",
        min_value=0, max_value=10, value=1, step=1
    )

with col3:
    urban_rural = st.radio(
        "Area type",
        options=["Urban", "Rural"],
        horizontal=True
    )

    landcover = st.selectbox(
        "Land cover type",
        options=[
            "Agriculture", "Forest", "Urban", "Wetland", "Plantation",
            "Scrub", "Bare Soil"
        ],
        index=0
    )

    soil_type = st.selectbox(
        "Soil type",
        options=["Loamy", "Clay", "Silty", "Sandy", "Peaty"],
        index=0
    )

# ─── Less important / optional fields ──────────────────────────────────
with st.expander("Advanced / optional features (recommended)", expanded=False):
    col_opt1, col_opt2 = st.columns(2)

    with col_opt1:
        drainage_index = st.slider("Drainage index (0–1)", 0.0, 1.0, 0.5, 0.05)
        ndvi = st.slider("NDVI (vegetation index)", -1.0, 1.0, 0.3, 0.05)
        ndwi = st.slider("NDWI (water index)", -1.0, 1.0, 0.0, 0.05)

    with col_opt2:
        infrastructure_score = st.slider("Infrastructure score (0–100)", 0, 100, 50, 5)
        population_density = st.number_input("Population density (per km²)", 10, 5000, 600, 50)
        built_up_percent = st.slider("Built-up area percentage", 0.0, 100.0, 25.0, 2.5)

# ─── Prepare input data ────────────────────────────────────────────────
# ─── Prepare input data ────────────────────────────────────────────────
input_data = {
    # Required / visible fields (user fills these)
    'district': district,
    'elevation_m': elevation_m,
    'distance_to_river_m': distance_to_river_m,
    'rainfall_7d_mm': rainfall_7d_mm,
    'monthly_rainfall_mm': monthly_rainfall_mm,
    'historical_flood_count': historical_flood_count,
    'urban_rural': urban_rural,
    'landcover': landcover,
    'soil_type': soil_type,
    'drainage_index': drainage_index,
    'ndvi': ndvi,
    'ndwi': ndwi,
    'infrastructure_score': infrastructure_score,
    'population_density_per_km2': population_density,
    'built_up_percent': built_up_percent,

    # Missing columns → provide safe defaults
    'latitude': 7.0,                    # rough center of SL
    'longitude': 80.0,
    'electricity': 'Grid',              # most common value
    'nearest_evac_km': 5.0,             # median-ish value
    'road_quality': 'Fair',             # common category
    'water_presence_flag': 'Unlikely',  # common category
    'water_supply': 'Municipal',        # common category
    'nearest_hospital_km': 8.0,         # median-ish
}

input_df = pd.DataFrame([input_data])

# ─── Prediction button ─────────────────────────────────────────────────
if st.button("Calculate Flood Risk Score", type="primary", use_container_width=True):
    with st.spinner("Predicting..."):
        try:
            prediction = pipeline.predict(input_df)[0]
            risk_level = "Low" if prediction < 30 else "Moderate" if prediction < 55 else "High" if prediction < 75 else "Very High"

            # ─── Result display ────────────────────────────────────────
            st.subheader("Prediction Result")

            fig = go.Figure(go.Indicator(
                mode="gauge+number+delta",
                value=prediction,
                domain={'x': [0, 1], 'y': [0, 1]},
                title={'text': "Flood Risk Score"},
                gauge={
                    'axis': {'range': [0, 100]},
                    'bar': {'color': "darkblue"},
                    'steps': [
                        {'range': [0, 30], 'color': "lightgreen"},
                        {'range': [30, 55], 'color': "gold"},
                        {'range': [55, 75], 'color': "orange"},
                        {'range': [75, 100], 'color': "red"}
                    ],
                    'threshold': {
                        'line': {'color': "red", 'width': 4},
                        'thickness': 0.75,
                        'value': prediction
                    }
                }
            ))

            fig.update_layout(
                height=350,
                margin=dict(l=20, r=20, t=50, b=20)
            )

            st.plotly_chart(fig, use_container_width=True)

            cols_res = st.columns([1, 2])
            with cols_res[0]:
                st.metric("Estimated Risk Score", f"{prediction:.1f}")
            with cols_res[1]:
                st.markdown(f"**Risk Level**: **{risk_level}**")

            st.info(f"""
            **Interpretation guide**  
            • 0–30   → Low risk  
            • 30–55  → Moderate risk  
            • 55–75  → High risk  
            • 75+    → Very high risk
            """)

        except Exception as e:
            st.error(f"Prediction error: {str(e)}")
            st.info("Please check that all required fields are filled correctly.")

# ─── Footer ────────────────────────────────────────────────────────────
st.markdown("---")
st.caption("Name: Lehaananth V. | Index No: 214247G | February 2026")