
import streamlit as st
import pandas as pd
import joblib


@st.cache_resource
def load_prediction_model():
    return joblib.load(
        "outputs/ml_pipeline/house_price_pipeline.pkl"
    )


@st.cache_data
def load_predictor_data():
    return pd.read_csv(
        "inputs/datasets/cleaned/house_prices_eda.csv",
        keep_default_na=False
    )


@st.cache_data
def load_model_features():
    return pd.read_csv(
        "outputs/ml_pipeline/model_features.csv"
    )["Feature"].tolist()


def page_price_predictor_body():

    st.header("Property Valuation")

    st.write(
        "Enter the characteristics of a property to "
        "estimate its sale price using the trained "
        "machine learning model."
    )

    pipeline = load_prediction_model()
    df = load_predictor_data()
    features = load_model_features()

    st.subheader("Enter Property Characteristics")

    feature_labels = {
        "1stFlrSF": "First Floor Area (sq ft)",
        "2ndFlrSF": "Second Floor Area (sq ft)",
        "BedroomAbvGr": "Number of Bedrooms",
        "BsmtExposure": "Basement Exposure",
        "BsmtFinSF1": "Finished Basement Area (sq ft)",
        "BsmtFinType1": "Basement Finish Type",
        "BsmtUnfSF": "Unfinished Basement Area (sq ft)",
        "GarageArea": "Garage Area (sq ft)",
        "GarageFinish": "Garage Finish",
        "GarageYrBlt": "Garage Construction Year",
        "GrLivArea": "Above Ground Living Area (sq ft)",
        "KitchenQual": "Kitchen Quality",
        "LotArea": "Lot Area (sq ft)",
        "LotFrontage": "Lot Frontage (ft)",
        "MasVnrArea": "Masonry Veneer Area (sq ft)",
        "OpenPorchSF": "Open Porch Area (sq ft)",
        "OverallCond": "Overall Condition",
        "OverallQual": "Overall Quality",
        "TotalBsmtSF": "Total Basement Area (sq ft)",
        "YearBuilt": "Year Built",
        "YearRemodAdd": "Year Remodelled"
    }


    category_labels = {
        "GarageFinish": {
            "Fin": "Finished",
            "RFn": "Rough Finished",
            "Unf": "Unfinished",
            "None": "No Garage"
        },
        "BsmtFinType1": {
            "GLQ": "Good Living Quarters",
            "ALQ": "Average Living Quarters",
            "BLQ": "Below Average Living Quarters",
            "Rec": "Recreation Room",
            "LwQ": "Low Quality Living Quarters",
            "Unf": "Unfinished",
            "None": "No Basement"
        },
        "BsmtExposure": {
            "Gd": "Good Exposure",
            "Av": "Average Exposure",
            "Mn": "Minimum Exposure",
            "No": "No Exposure",
            "None": "No Basement"
        },
        "KitchenQual": {
            "Ex": "Excellent",
            "Gd": "Good",
            "TA": "Typical / Average",
            "Fa": "Fair",
            "Po": "Poor"
        }
    }

    user_inputs = {}

    with st.form("house_price_prediction_form"):

        columns = st.columns(3)

        for i, feature in enumerate(features):

            with columns[i % 3]:

                label = feature_labels.get(feature, feature)

                if pd.api.types.is_numeric_dtype(df[feature]):

                    user_inputs[feature] = st.number_input(
                        label,
                        min_value=int(df[feature].min()),
                        max_value=int(df[feature].max()),
                        value=int(df[feature].median()),
                        step=1,
                        key=feature
                    )

                else:

                    options = sorted(df[feature].unique().tolist())
                    default = df[feature].mode().iloc[0]

                    
                    user_inputs[feature] = st.selectbox(
                        label,
                        options=options,
                        index=options.index(default),
                        format_func=lambda x: category_labels.get(
                            feature, {}
                        ).get(x, x),
                        key=feature
                    )


        submitted = st.form_submit_button("Predict Sale Price")

    if submitted:

        # Validate above ground living area
        if user_inputs["GrLivArea"] < (
            user_inputs["1stFlrSF"] + user_inputs["2ndFlrSF"]
        ):
            st.error(
                "Above ground living area cannot be smaller "
                "than the combined first and second floor areas."
            )
            return

        # Validate basement areas
        if user_inputs["TotalBsmtSF"] > 0:
            if (
                user_inputs["BsmtFinSF1"] +
                user_inputs["BsmtUnfSF"]
                > user_inputs["TotalBsmtSF"]
            ):
                st.error(
                    "Finished and unfinished basement areas "
                    "cannot exceed the total basement area."
                )
                return

        # Validate construction and remodelling years
        if user_inputs["YearRemodAdd"] < user_inputs["YearBuilt"]:
            st.error(
                "The remodelling year cannot be earlier "
                "than the construction year."
            )
            return

        # Ensure consistency for properties without a garage
        if user_inputs["GarageArea"] == 0:
            user_inputs["GarageFinish"] = "None"
            user_inputs["GarageYrBlt"] = 0

        # Ensure consistency for properties without a basement
        if user_inputs["TotalBsmtSF"] == 0:
            user_inputs["BsmtExposure"] = "None"
            user_inputs["BsmtFinType1"] = "None"
            user_inputs["BsmtFinSF1"] = 0
            user_inputs["BsmtUnfSF"] = 0

        # Create a DataFrame using the required feature order
        input_df = pd.DataFrame(
            [user_inputs],
            columns=features
        )

        # Generate the predicted sale price
        prediction = pipeline.predict(input_df)[0]

        st.success("Property prediction completed successfully.")

        st.metric(
            label="Estimated Sale Price",
            value=f"${prediction:,.2f}"
        )

        st.caption(
            "This prediction is an estimate based on historical "
            "housing data and does not guarantee the actual "
            "sale price of the property."
        )

        with st.expander("Show property characteristics used"):
            st.dataframe(
                input_df,
                hide_index=True,
                use_container_width=True
            )
