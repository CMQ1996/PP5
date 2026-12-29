
import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns


@st.cache_data
def load_hypothesis_data():
    return pd.read_csv(
        "inputs/datasets/cleaned/house_prices_eda.csv",
        keep_default_na=False
    )


def page_hypotheses_body():

    st.header("Project Hypotheses and Validation")

    st.write(
        "This page presents the project hypotheses "
        "and the findings from the exploratory data analysis."
    )

    st.info(
        "This analysis addresses Business Requirement 1 "
        "by investigating the relationship between property "
        "characteristics and sale prices."
    )

    df = load_hypothesis_data()

    # Hypothesis 1
    st.subheader("Hypothesis 1 — Overall Quality")

    st.write(
        "Properties with higher overall quality tend "
        "to achieve higher sale prices."
    )

    correlation = df["OverallQual"].corr(df["SalePrice"])

    st.metric("Pearson Correlation", f"{correlation:.3f}")

    fig, ax = plt.subplots(figsize=(10, 4))

    sns.boxplot(
        data=df,
        x="OverallQual",
        y="SalePrice",
        color="steelblue",
        ax=ax
    )

    ax.set_title("Overall Quality vs Sale Price")
    ax.set_xlabel("Overall Quality")
    ax.set_ylabel("Sale Price ($)")

    fig.tight_layout()
    st.pyplot(fig)
    plt.close(fig)

    st.success(
        "Supported: Overall quality has a strong positive "
        "relationship with sale price."
    )

    st.divider()

    # Hypothesis 2
    st.subheader("Hypothesis 2 — Living Area")

    st.write(
        "Properties with larger above-ground living areas "
        "tend to achieve higher sale prices."
    )

    correlation = df["GrLivArea"].corr(df["SalePrice"])

    st.metric("Pearson Correlation", f"{correlation:.3f}")

    fig, ax = plt.subplots(figsize=(10, 4))

    sns.scatterplot(
        data=df,
        x="GrLivArea",
        y="SalePrice",
        alpha=0.6,
        ax=ax
    )

    ax.set_title("Living Area vs Sale Price")
    ax.set_xlabel("Above Ground Living Area (sq ft)")
    ax.set_ylabel("Sale Price ($)")

    fig.tight_layout()
    st.pyplot(fig)
    plt.close(fig)

    st.success(
        "Supported: Larger living areas are strongly "
        "associated with higher sale prices."
    )

    st.divider()

    # Hypothesis 3
    st.subheader("Hypothesis 3 — Construction Year")

    st.write(
        "More recently constructed properties tend "
        "to achieve higher sale prices."
    )

    correlation = df["YearBuilt"].corr(df["SalePrice"])

    st.metric("Pearson Correlation", f"{correlation:.3f}")

    fig, ax = plt.subplots(figsize=(10, 4))

    sns.scatterplot(
        data=df,
        x="YearBuilt",
        y="SalePrice",
        alpha=0.6,
        ax=ax
    )

    ax.set_title("Construction Year vs Sale Price")
    ax.set_xlabel("Year Built")
    ax.set_ylabel("Sale Price ($)")

    fig.tight_layout()
    st.pyplot(fig)
    plt.close(fig)

    st.success(
        "Supported: Construction year has a moderate "
        "positive relationship with sale price."
    )

    st.divider()

    # Overall conclusions
    st.subheader("Overall Conclusions")

    st.markdown(
        """
        - All three hypotheses are supported by the
          exploratory data analysis.
        - Overall quality has the strongest relationship
          with sale price among the three characteristics.
        - Above-ground living area is also an important
          indicator of property value.
        - More recently constructed properties generally
          achieve higher sale prices.
        - These findings help the client understand the
          characteristics associated with property value.
        """
    )

    st.warning(
        "Correlation does not imply causation. These findings "
        "represent exploratory evidence rather than formal "
        "statistical hypothesis tests."
    )
