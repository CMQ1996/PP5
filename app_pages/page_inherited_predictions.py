
import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns


@st.cache_data
def load_prediction_results():

    predictions = pd.read_csv(
        "outputs/predictions/inherited_property_predictions.csv"
    )

    summary = pd.read_csv(
        "outputs/predictions/prediction_summary.csv"
    )

    properties = pd.read_csv(
        "inputs/datasets/processed/X_inherited.csv",
        keep_default_na=False
    )

    return predictions, summary, properties


def page_inherited_predictions_body():

    st.header("Inherited Portfolio")

    predictions, summary, properties = load_prediction_results()

    # Prediction summary
    st.subheader("Inherited Property Valuation Summary")

    total = summary["Combined Predicted Sale Price"].iloc[0]
    average = summary["Average Predicted Sale Price"].iloc[0]
    count = int(summary["Number of Properties"].iloc[0])

    col1, col2, col3 = st.columns(3)

    col1.metric("Inherited Properties", count)

    col2.metric(
        "Combined Predicted Sale Price",
        f"${total:,.2f}"
    )

    col3.metric(
        "Average Predicted Sale Price",
        f"${average:,.2f}"
    )

    # Individual predictions
    st.subheader("Individual Property Predictions")

    st.dataframe(
        predictions.style.format({
            "Predicted Sale Price": "${:,.2f}"
        }),
        hide_index=True,
        use_container_width=True
    )

    # Inherited property characteristics
    with st.expander("Compare Property Characteristics"):

        st.write(
            "Compare the individual characteristics of "
            "your four inherited properties alongside "
            "their estimated sale prices."
        )

        feature_labels = {
            "1stFlrSF": "First Floor Area (sq ft)",
            "2ndFlrSF": "Second Floor Area (sq ft)",
            "BedroomAbvGr": "Bedrooms Above Ground",
            "BsmtExposure": "Basement Exposure",
            "BsmtFinSF1": "Finished Basement Area Type 1 (sq ft)",
            "BsmtFinType1": "Basement Finish Type",
            "BsmtUnfSF": "Unfinished Basement Area (sq ft)",
            "GarageArea": "Garage Area (sq ft)",
            "GarageFinish": "Garage Finish",
            "GarageYrBlt": "Garage Construction Year",
            "GrLivArea": "Above-Ground Living Area (sq ft)",
            "KitchenQual": "Kitchen Quality",
            "LotArea": "Lot Area (sq ft)",
            "LotFrontage": "Lot Frontage (ft)",
            "MasVnrArea": "Masonry Veneer Area (sq ft)",
            "OpenPorchSF": "Open Porch Area (sq ft)",
            "OverallCond": "Overall Condition (1-10)",
            "OverallQual": "Overall Quality (1-10)",
            "TotalBsmtSF": "Total Basement Area (sq ft)",
            "YearBuilt": "Construction Year",
            "YearRemodAdd": "Remodel Year"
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

        property_details = properties.copy()

        # Convert categorical codes to readable descriptions
        for feature, labels in category_labels.items():

            if feature in property_details.columns:

                property_details[feature] = (
                    property_details[feature].replace(labels)
                )

        # Format numerical property characteristics
        numerical_columns = property_details.select_dtypes(
            include="number"
        ).columns

        for feature in numerical_columns:

            property_details[feature] = (
                property_details[feature].map(
                    lambda value: f"{value:,.0f}"
                )
            )

        # Remove commas from construction years
        year_columns = [
            "YearBuilt",
            "YearRemodAdd",
            "GarageYrBlt"
        ]

        for feature in year_columns:

            property_details[feature] = (
                property_details[feature]
                .astype(str)
                .str.replace(",", "", regex=False)
            )

        property_details["GarageYrBlt"] = (
            property_details["GarageYrBlt"]
            .replace("0", "No Garage")
        )

        # Use client-friendly feature names
        property_details = property_details.rename(
            columns=feature_labels
        )

        # Add estimated sale prices
        property_details.insert(
            0,
            "Estimated Sale Price",
            predictions["Predicted Sale Price"].map(
                lambda value: f"${value:,.2f}"
            ).to_numpy()
        )

        # Label properties and transpose for comparison
        property_details.index = predictions["Property"].tolist()

        comparison_table = property_details.T

        comparison_table.index.name = "Property Characteristic"

        comparison_table = comparison_table.reset_index()

        st.dataframe(
            comparison_table,
            hide_index=True,
            use_container_width=True,
            height=810
        )

        st.caption(
            "Property characteristics are taken from the "
            "prepared inherited housing dataset. Estimated "
            "sale prices are generated by the trained "
            "valuation model."
        )

    # Prediction visualisation
    st.subheader("Predicted Sale Price Comparison")

    fig, ax = plt.subplots(figsize=(10, 5))

    sns.barplot(
        data=predictions,
        x="Property",
        y="Predicted Sale Price",
        color="steelblue",
        ax=ax
    )

    for container in ax.containers:
        ax.bar_label(
            container,
            labels=[
                f"${value:,.2f}"
                for value in container.datavalues
            ],
            padding=5
        )

    ax.set_xlabel("Inherited Property")
    ax.set_ylabel("Predicted Sale Price ($)")

    ax.set_ylim(
        0,
        predictions["Predicted Sale Price"].max() * 1.15
    )

    plt.tight_layout()

    st.pyplot(fig)
    plt.close(fig)

    # Prediction findings
    st.subheader("Key Findings")

    highest = predictions.loc[
        predictions["Predicted Sale Price"].idxmax()
    ]

    lowest = predictions.loc[
        predictions["Predicted Sale Price"].idxmin()
    ]

    st.write(
        f"- {highest['Property']} has the highest predicted "
        f"sale price of "
        f"${highest['Predicted Sale Price']:,.2f}."
    )

    st.write(
        f"- {lowest['Property']} has the lowest predicted "
        f"sale price of "
        f"${lowest['Predicted Sale Price']:,.2f}."
    )

    st.write(
        f"- The combined predicted sale price of all "
        f"four inherited properties is ${total:,.2f}."
    )

    st.warning(
        "These predictions are estimates based on "
        "historical housing data and are not guaranteed "
        "market valuations."
    )
