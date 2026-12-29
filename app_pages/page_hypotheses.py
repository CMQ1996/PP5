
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

    st.header("Property Price Drivers")

    st.write(
        "Discover how key property characteristics "
        "are associated with residential sale prices."
    )

    df = load_hypothesis_data()

    quality_corr = df["OverallQual"].corr(df["SalePrice"])
    living_corr = df["GrLivArea"].corr(df["SalePrice"])
    year_corr = df["YearBuilt"].corr(df["SalePrice"])

    # Key indicators
    col1, col2, col3 = st.columns(3)

    with col1:
        st.metric("Property Quality", f"{quality_corr:.3f}")

    with col2:
        st.metric("Living Space", f"{living_corr:.3f}")

    with col3:
        st.metric("Construction Year", f"{year_corr:.3f}")

    st.caption(
        "Pearson correlation with sale price. Values closer "
        "to 1 indicate a stronger positive linear relationship."
    )

    st.divider()

    # Property quality
    st.subheader("Property Quality")

    st.write(
        "Higher-quality properties tend to achieve "
        "higher sale prices."
    )

    fig, ax = plt.subplots(figsize=(10, 4))

    sns.boxplot(
        data=df,
        x="OverallQual",
        y="SalePrice",
        color="steelblue",
        ax=ax
    )

    ax.set_title("Property Quality vs Sale Price")
    ax.set_xlabel("Overall Property Quality")
    ax.set_ylabel("Sale Price ($)")

    fig.tight_layout()
    st.pyplot(fig)
    plt.close(fig)

    st.markdown(
        "**Key insight:** Overall property quality has "
        "the strongest association with sale price "
        "among the three characteristics examined."
    )

    st.divider()

    # Living space
    st.subheader("Living Space")

    st.write(
        "Properties offering larger above-ground living "
        "areas generally achieve higher sale prices."
    )

    fig, ax = plt.subplots(figsize=(10, 4))

    sns.scatterplot(
        data=df,
        x="GrLivArea",
        y="SalePrice",
        alpha=0.6,
        color="steelblue",
        ax=ax
    )

    ax.set_title("Living Space vs Sale Price")
    ax.set_xlabel("Above Ground Living Area (sq ft)")
    ax.set_ylabel("Sale Price ($)")

    fig.tight_layout()
    st.pyplot(fig)
    plt.close(fig)

    st.markdown(
        "**Key insight:** Above-ground living space "
        "has a strong positive association with "
        "property sale prices."
    )

    st.divider()

    # Property age
    st.subheader("Property Age")

    st.write(
        "More recently constructed properties tend "
        "to achieve higher sale prices."
    )

    fig, ax = plt.subplots(figsize=(10, 4))

    sns.scatterplot(
        data=df,
        x="YearBuilt",
        y="SalePrice",
        alpha=0.6,
        color="steelblue",
        ax=ax
    )

    ax.set_title("Construction Year vs Sale Price")
    ax.set_xlabel("Year Built")
    ax.set_ylabel("Sale Price ($)")

    fig.tight_layout()
    st.pyplot(fig)
    plt.close(fig)

    st.markdown(
        "**Key insight:** Newer properties generally "
        "achieve higher sale prices, although construction "
        "year has a weaker association than property "
        "quality and living space."
    )

    st.divider()

    # Client-facing summary
    st.subheader("What This Means for Your Property")

    st.write(
        "Property quality, living space and construction "
        "year provide useful insights into differences "
        "in residential property values. These characteristics "
        "should be considered alongside other property features "
        "when estimating a potential sale price."
    )

    # Hypothesis validation
    with st.expander("Analysis and Hypothesis Validation"):

        st.markdown(
            """
            **Hypothesis 1 — Property Quality**

            Higher overall property quality is associated
            with higher sale prices.

            **Hypothesis 2 — Living Space**

            Larger above-ground living areas are associated
            with higher sale prices.

            **Hypothesis 3 — Construction Year**

            More recently constructed properties are
            associated with higher sale prices.
            """
        )

        validation_results = pd.DataFrame({
            "Property Characteristic": [
                "Overall Property Quality",
                "Above-Ground Living Area",
                "Construction Year"
            ],
            "Pearson Correlation": [
                quality_corr,
                living_corr,
                year_corr
            ],
            "Conclusion": [
                "Supported",
                "Supported",
                "Supported"
            ]
        })

        st.dataframe(
            validation_results.style.format({
                "Pearson Correlation": "{:.3f}"
            }),
            hide_index=True,
            use_container_width=True
        )

        st.write(
            "All three hypotheses are supported by "
            "the exploratory data analysis."
        )

    st.caption(
        "Correlation does not imply causation. These "
        "findings represent exploratory evidence rather "
        "than formal statistical hypothesis tests."
    )
