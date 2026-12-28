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

    return predictions, summary


def page_inherited_predictions_body():

    st.header("Inherited Property Predictions")

    st.info(
        "Business Requirement 2: Predict the individual "
        "and combined sale prices of the four inherited "
        "properties."
    )

    predictions, summary = load_prediction_results()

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