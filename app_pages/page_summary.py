import streamlit as st


def page_summary_body():

    st.header("Project Summary")

    st.subheader("Project Background")

    st.write(
        "Heritage Housing aims to understand the factors "
        "that influence residential property sale prices "
        "and predict the value of inherited properties "
        "in Ames, Iowa, USA."
    )

    st.subheader("Project Dataset")

    st.write(
        "The project uses historical housing data containing "
        "1,460 residential property records and 23 original "
        "predictor features describing property characteristics."
    )

    st.subheader("Business Requirements")

    st.info(
        "**Business Requirement 1:** "
        "Understand how property characteristics are associated "
        "with house sale prices."
    )

    st.info(
        "**Business Requirement 2:** "
        "Predict the individual and combined sale prices "
        "of four inherited properties and provide a tool "
        "for estimating the sale prices of other properties."
    )

    st.subheader("Project Overview")

    col1, col2, col3 = st.columns(3)

    col1.metric("Historical Properties", "1,460")
    col2.metric("Inherited Properties", "4")
    col3.metric("Model Test R²", "0.8972")

    st.subheader("Project Documentation")

    st.markdown(
        "For further information, visit the "
        "[project GitHub repository]"
        "(https://github.com/CMQ1996/PP5)."
    )