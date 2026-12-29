
import streamlit as st

from app_pages.page_summary import page_summary_body
from app_pages.page_house_price_analysis import (
    page_house_price_analysis_body
)
from app_pages.page_inherited_predictions import (
    page_inherited_predictions_body
)
from app_pages.page_price_predictor import (
    page_price_predictor_body
)
from app_pages.page_hypotheses import page_hypotheses_body
from app_pages.page_ml_performance import page_ml_performance_body


# Application configuration
st.set_page_config(
    page_title="Heritage Housing",
    page_icon="🏠",
    layout="wide",
    initial_sidebar_state="expanded"
)


# Sidebar branding and navigation
with st.sidebar:

    st.title("🏠 Heritage Housing")

    st.caption("Property Intelligence & Valuation")

    st.divider()

    page = st.radio(
        "Navigation",
        [
            "Overview",
            "Market Insights",
            "Inherited Portfolio",
            "Property Valuation",
            "Property Price Drivers",
            "Model Reliability"
        ],
        label_visibility="collapsed"
    )

    st.divider()

    st.caption("Ames, Iowa | USA")


# Page navigation
if page == "Overview":
    page_summary_body()

elif page == "Market Insights":
    page_house_price_analysis_body()

elif page == "Inherited Portfolio":
    page_inherited_predictions_body()

elif page == "Property Valuation":
    page_price_predictor_body()

elif page == "Property Price Drivers":
    page_hypotheses_body()

elif page == "Model Reliability":
    page_ml_performance_body()
