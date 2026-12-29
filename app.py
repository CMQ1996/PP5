import streamlit as st

from app_pages.page_summary import page_summary_body

from app_pages.page_house_price_analysis import (
    page_house_price_analysis_body
)

from app_pages.page_inherited_predictions import (
    page_inherited_predictions_body
)

from app_pages.page_price_predictor import page_price_predictor_body

from app_pages.page_hypotheses import page_hypotheses_body

# Configure the Streamlit application
st.set_page_config(
    page_title="Heritage Housing",
    page_icon="🏠",
    layout="wide"
)


# Application title
st.title("Heritage Housing")

st.subheader("House Price Analysis and Prediction")

st.write(
    "Welcome to the Heritage Housing dashboard. "
    "This application provides insights into housing "
    "sale prices and machine learning predictions."
)

# Sidebar navigation
st.sidebar.title("Navigation")

page = st.sidebar.radio(
    "Select a page",
    [
        "Project Summary",
        "House Price Analysis",
        "Inherited Property Predictions",
        "Interactive House Price Predictor",
        "Project Hypotheses and Validation",
        "Machine Learning Performance"
    ]
)


if page == "Project Summary":
    page_summary_body()

elif page == "House Price Analysis":
    page_house_price_analysis_body()

elif page == "Inherited Property Predictions":
    page_inherited_predictions_body()

elif page == "Interactive House Price Predictor":
    page_price_predictor_body()

elif page == "Project Hypotheses and Validation":
    page_hypotheses_body()

else:
    st.header(page)
    st.info("This page is currently under development.")
