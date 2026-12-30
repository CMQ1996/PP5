
import streamlit as st
import pandas as pd
import plotly.express as px


@st.cache_data
def load_portfolio_data():

    predictions = pd.read_csv(
        "outputs/predictions/inherited_property_predictions.csv"
    )

    summary = pd.read_csv(
        "outputs/predictions/prediction_summary.csv"
    )

    return predictions, summary


def page_summary_body():

    # Responsive layout
    st.markdown("""
        <style>
        [data-testid="stMetricValue"] {
            font-size: clamp(1.3rem, 2.2vw, 2.25rem);
        }

        [data-testid="stMetricValue"] > div {
            white-space: normal !important;
            overflow: visible !important;
            text-overflow: clip !important;
            overflow-wrap: anywhere;
        }

        [data-testid="stMetricLabel"] p {
            white-space: normal !important;
        }

        @media screen and (max-width: 900px) {
            [data-testid="stHorizontalBlock"] {
                flex-wrap: wrap !important;
            }

            [data-testid="stHorizontalBlock"] > [data-testid="column"] {
                flex: 1 1 100% !important;
                width: 100% !important;
                min-width: 0 !important;
            }

            [data-testid="stMetricValue"] {
                font-size: 1.8rem !important;
            }
        }
        </style>
        """, unsafe_allow_html=True)

    predictions, summary = load_portfolio_data()

    total = summary["Combined Predicted Sale Price"].iloc[0]
    average = summary["Average Predicted Sale Price"].iloc[0]
    count = int(summary["Number of Properties"].iloc[0])

    # Welcome section
    st.title("Property Portfolio Overview")

    st.caption(
        "Property intelligence and valuation | Ames, Iowa, USA"
    )

    st.write(
        "Explore your property portfolio, discover what "
        "drives house prices and estimate property values."
    )

    st.divider()

    # Portfolio metrics
    st.subheader("Portfolio at a Glance")

    col1, col2, col3 = st.columns(3)

    with col1:
        with st.container(border=True):
            st.metric(
                "Estimated Portfolio Value",
                f"${total:,.2f}"
            )

    with col2:
        with st.container(border=True):
            st.metric(
                "Inherited Properties",
                count
            )

    with col3:
        with st.container(border=True):
            st.metric(
                "Average Property Value",
                f"${average:,.2f}"
            )

    # Portfolio chart
    st.subheader("Your Property Portfolio")

    fig = px.bar(
        predictions,
        x="Predicted Sale Price",
        y="Property",
        orientation="h",
        text="Predicted Sale Price",
        color_discrete_sequence=["#168078"]
    )

    fig.update_traces(
        texttemplate="$%{x:,.2f}",
        textposition="outside",
        cliponaxis=False,
        hovertemplate=(
            "%{y}<br>"
            "Estimated value: $%{x:,.2f}"
            "<extra></extra>"
        )
    )

    fig.update_layout(
        height=320,
        xaxis_title="Estimated Sale Price ($)",
        yaxis_title=None,
        showlegend=False,
        margin=dict(l=10, r=20, t=10, b=10),
        yaxis=dict(autorange="reversed"),
        xaxis=dict(
            tickprefix="$",
            range=[
                0,
                predictions["Predicted Sale Price"].max() * 1.3
            ]
        )
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )

    st.divider()

    # Project dataset summary and client requirements
    st.subheader("About This Analysis")

    st.write(
        "This property valuation service uses historical "
        "residential housing data from Ames, Iowa, to "
        "identify property price drivers and estimate "
        "potential sale prices."
    )

    col1, col2, col3 = st.columns(3)

    with col1:
        st.metric("Historical Property Records", "1,460")

    with col2:
        st.metric("Model Input Features", "21")

    with col3:
        st.metric("Inherited Properties", count)

    with st.expander("Data and Client Objectives"):

        st.markdown("""
        **Dataset**

        The analysis uses publicly available housing data
        containing residential property characteristics
        and historical sale prices in Ames, Iowa, USA.

        Property characteristics include overall quality,
        living area, garage size, basement features and
        construction year.

        **Client Objectives**

        - Understand which property characteristics are
          most strongly associated with house sale prices.
        - Estimate individual and combined sale prices
          for the four inherited properties.
        - Estimate the sale price of other residential
          properties in Ames, Iowa.

        **Prediction Performance**

        The agreed performance target is an R² score
        of at least 0.75 on both the training and test
        datasets.

        **Data Source**

        [Housing Prices Dataset — Kaggle](https://www.kaggle.com/codeinstitute/housing-prices-data)
        """)

    st.divider()

    # Application features
    st.subheader("Explore Your Property Insights")

    col1, col2 = st.columns(2)

    with col1:

        with st.container(border=True):

            st.markdown("### 📊 Market Insights")

            st.write(
                "Discover the property characteristics "
                "associated with higher sale prices."
            )

        with st.container(border=True):

            st.markdown("### 🏘️ Inherited Portfolio")

            st.write(
                "Explore individual property valuations "
                "and your combined portfolio value."
            )

    with col2:

        with st.container(border=True):

            st.markdown("### 🏠 Property Valuation")

            st.write(
                "Estimate a property's sale price using "
                "its individual characteristics."
            )

        with st.container(border=True):

            st.markdown("### 📈 Model Reliability")

            st.write(
                "Explore the accuracy and reliability "
                "of our predictive model."
            )

    with st.container(border=True):

        st.markdown("### 🔍 Property Price Drivers")

        st.write(
            "Understand how property quality, living "
            "space and construction year are associated "
            "with residential sale prices."
        )

    st.caption(
        "Select a page from the sidebar to explore further."
    )

    st.divider()

    st.caption(
        "Property valuations are estimates generated from "
        "historical housing data and are not guaranteed "
        "market valuations."
    )
