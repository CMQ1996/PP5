import streamlit as st
import pandas as pd
import joblib


@st.cache_resource
def load_prediction_model():
    """Load the trained machine learning pipeline."""
    return joblib.load(
        "outputs/ml_pipeline/house_price_pipeline.pkl"
    )


@st.cache_data
def load_predictor_data():
    """Load historical property data for prediction inputs."""
    return pd.read_csv(
        "inputs/datasets/cleaned/house_prices_eda.csv",
        keep_default_na=False
    )


@st.cache_data
def load_model_features():
    """Load the required model input features."""
    return pd.read_csv(
        "outputs/ml_pipeline/model_features.csv"
    )["Feature"].tolist()


def predict_sale_price(pipeline, input_df):
    """Generate an estimated property sale price."""
    return pipeline.predict(input_df)[0]