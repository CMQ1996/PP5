import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns


@st.cache_data
def load_housing_data():
    return pd.read_csv(
        "inputs/datasets/cleaned/house_prices_eda.csv",
        keep_default_na=False
    )


def page_house_price_analysis_body():

    st.header("Market Insights")

    df = load_housing_data()

    # Dataset overview
    st.subheader("Housing Dataset")

    st.write(
        "The analysis uses 1,460 historical residential "
        "property records."
    )

    if st.checkbox("Show housing dataset"):
        st.dataframe(df)

    # Sale price distribution
    st.subheader("Sale Price Distribution")

    fig, ax = plt.subplots(figsize=(10, 5))

    sns.histplot(
        data=df,
        x="SalePrice",
        kde=True,
        color="steelblue",
        ax=ax
    )

    ax.set_xlabel("Sale Price ($)")
    ax.set_ylabel("Number of Properties")

    st.pyplot(fig)
    plt.close(fig)

    # Correlation analysis
    st.subheader("Correlation with Sale Price")

    correlations = (
        df.select_dtypes(include="number")
        .corr()["SalePrice"]
        .drop("SalePrice")
        .sort_values()
    )

    fig, ax = plt.subplots(figsize=(10, 7))

    correlations.plot(
        kind="barh",
        color="steelblue",
        ax=ax
    )

    ax.set_xlabel("Pearson Correlation")
    ax.set_ylabel("Property Feature")

    st.pyplot(fig)
    plt.close(fig)

    st.write(
        "Overall quality, above-ground living area and "
        "garage area are among the features most strongly "
        "associated with house sale prices."
    )

    
    # Interactive feature analysis
    st.subheader("Property Feature Analysis")

    feature_labels = {
        "OverallQual": "Overall Property Quality",
        "GrLivArea": "Above-Ground Living Area",
        "GarageArea": "Garage Area",
        "TotalBsmtSF": "Total Basement Area",
        "1stFlrSF": "First Floor Area",
        "YearBuilt": "Year Built",
        "YearRemodAdd": "Year Remodeled",
        "KitchenQual": "Kitchen Quality",
        "GarageFinish": "Garage Finish",
        "BsmtExposure": "Basement Exposure",
        "BsmtFinType1": "Basement Finish Type"
    }

    feature = st.selectbox(
        "Select a property feature",
        options=list(feature_labels.keys()),
        format_func=lambda x: feature_labels[x]
    )


    fig, ax = plt.subplots(figsize=(10, 5))

    if feature in [
        "OverallQual",
        "KitchenQual",
        "GarageFinish",
        "BsmtExposure",
        "BsmtFinType1"
    ]:
        sns.boxplot(
            data=df,
            x=feature,
            y="SalePrice",
            color="steelblue",
            ax=ax
        )

    else:
        sns.scatterplot(
            data=df,
            x=feature,
            y="SalePrice",
            alpha=0.6,
            color="steelblue",
            ax=ax
        )

    
    ax.set_xlabel(feature_labels[feature])
    ax.set_ylabel("Sale Price ($)")
    ax.set_title(f"{feature_labels[feature]} vs Sale Price")


    plt.tight_layout()

    st.pyplot(fig)
    plt.close(fig)

    # Key findings
    st.subheader("Key Findings")

    st.markdown("""
    - Higher overall property quality is associated
      with higher sale prices.
    - Larger above-ground living areas are associated
      with higher sale prices.
    - More recently constructed properties tend to
      achieve higher sale prices.
    - Correlation indicates association and does not
      establish causation.
    """)