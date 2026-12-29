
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

    st.caption(
        "Select a page from the sidebar to explore further."
    )

    st.divider()

    st.caption(
        "Property valuations are estimates generated from "
        "historical housing data and are not guaranteed "
        "market valuations."
    )

    st.markdown(
        "[Project documentation]"
        "(https://github.com/CMQ1996/PP5)"
    )
