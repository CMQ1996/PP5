
import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import joblib


@st.cache_resource
def load_ml_pipeline():
    return joblib.load(
        "outputs/ml_pipeline/house_price_pipeline.pkl"
    )


@st.cache_data
def load_ml_results():

    performance = pd.read_csv(
        "outputs/ml_pipeline/model_performance.csv"
    )

    hyperparameters = pd.read_csv(
        "outputs/ml_pipeline/best_hyperparameters.csv"
    )

    X_test = pd.read_csv(
        "inputs/datasets/processed/X_test.csv",
        keep_default_na=False,
        na_values=[""]
    )

    y_test = pd.read_csv(
        "inputs/datasets/processed/y_test.csv"
    )["SalePrice"]

    return performance, hyperparameters, X_test, y_test


def page_ml_performance_body():

    st.header("Model Reliability")

    st.write(
        "This page presents the performance of the final "
        "machine learning model used to predict house sale prices."
    )

    pipeline = load_ml_pipeline()

    performance, hyperparameters, X_test, y_test = (
        load_ml_results()
    )

    # Model overview
    st.subheader("Final Model Overview")

    st.markdown(
        """
        - **Model:** Gradient Boosting Regressor
        - **Historical properties:** 1,460
        - **Training properties:** 1,168
        - **Testing properties:** 292
        - **Original model features:** 21
        - **Cross-validation:** 5 folds
        - **Optimisation:** GridSearchCV
        - **Performance target:** R² of at least 0.75
        """
    )

    st.write(
        "Gradient Boosting was selected after comparing "
        "multiple regression models. Hyperparameter tuning "
        "improved its cross-validation performance."
    )

    st.divider()

    # Model performance
    st.subheader("Model Performance Metrics")

    train_r2 = performance.loc[
        performance["Dataset"] == "Training", "R2"
    ].iloc[0]

    test_r2 = performance.loc[
        performance["Dataset"] == "Test", "R2"
    ].iloc[0]

    col1, col2, col3 = st.columns(3)

    col1.metric("Training R²", f"{train_r2:.4f}")
    col2.metric("Test R²", f"{test_r2:.4f}")
    col3.metric("Target R²", "0.7500")

    st.dataframe(
        performance.style.format({
            "R2": "{:.4f}",
            "MAE": "${:,.2f}",
            "RMSE": "${:,.2f}"
        }),
        hide_index=True,
        use_container_width=True
    )

    if train_r2 >= 0.75 and test_r2 >= 0.75:
        st.success(
            "The model exceeds the R² performance target "
            "on both the training and testing datasets."
        )
    else:
        st.warning(
            "The model has not met the performance target "
            "on both datasets."
        )

    st.markdown(
        """
        - **R²:** Measures the proportion of variation in
          sale prices explained by the model.
        - **MAE:** Average absolute prediction error in dollars.
        - **RMSE:** Prediction error measure that penalises
          larger errors more heavily.
        """
    )

    # Performance comparison chart
    fig, ax = plt.subplots(figsize=(10, 4))

    sns.barplot(
        data=performance,
        x="Dataset",
        y="R2",
        color="steelblue",
        ax=ax
    )

    ax.axhline(
        0.75,
        color="red",
        linestyle="--",
        label="Performance Target"
    )

    for container in ax.containers:
        ax.bar_label(container, fmt="%.4f", padding=3)

    ax.set_ylim(0, 1.1)
    ax.set_title("Training and Testing R² Performance")
    ax.set_ylabel("R² Score")
    ax.legend()

    fig.tight_layout()
    st.pyplot(fig)
    plt.close(fig)

    st.divider()

    # Machine learning pipeline
    st.subheader("Machine Learning Pipeline")

    st.write(
        "The trained pipeline automatically prepares property "
        "information and generates estimated sale prices using "
        "the same preprocessing and prediction process."
    )

    with st.expander("View Machine Learning Pipeline"):

        st.graphviz_chart(
            """
            digraph {
                rankdir=TB;

                node [
                    shape=box,
                    style="rounded,filled",
                    fillcolor="#E8F4F2",
                    color="#168078",
                    fontcolor="#183B38",
                    fontname="Arial",
                    margin="0.2,0.15"
                ];

                edge [
                    color="#168078"
                ];

                input [
                    label="Property Data\\n21 Original Features"
                ];

                numerical [
                    label="Numerical Features\\n17 Features"
                ];

                categorical [
                    label="Categorical Features\\n4 Features"
                ];

                median [
                    label="Median Imputation"
                ];

                mode [
                    label="Most Frequent Imputation"
                ];

                encoding [
                    label="One-Hot Encoding"
                ];

                processed [
                    label="Preprocessed Data\\n37 Transformed Features"
                ];

                model [
                    label="Gradient Boosting Regressor"
                ];

                output [
                    label="Predicted Sale Price ($)",
                    fillcolor="#168078",
                    fontcolor="white"
                ];

                input -> numerical;
                input -> categorical;

                numerical -> median;
                categorical -> mode;

                mode -> encoding;

                median -> processed;
                encoding -> processed;

                processed -> model;
                model -> output;

                {rank=same; numerical; categorical;}
            }
            """,
            use_container_width=True
        )

        st.markdown("#### Pipeline Stages")

        pipeline_stages = pd.DataFrame({
            "Stage": [
                "Numerical preprocessing",
                "Categorical preprocessing",
                "Categorical encoding",
                "Feature transformation",
                "Price prediction"
            ],
            "Method": [
                "Median imputation",
                "Most frequent imputation",
                "One-hot encoding",
                "ColumnTransformer",
                "GradientBoostingRegressor"
            ],
            "Purpose": [
                "Handle missing numerical values",
                "Handle missing categorical values",
                "Convert categories into numerical features",
                "Combine prepared numerical and categorical features",
                "Estimate the property sale price"
            ]
        })

        st.dataframe(
            pipeline_stages,
            hide_index=True,
            use_container_width=True
        )

        st.markdown("#### Saved Pipeline Components")

        saved_pipeline_steps = pd.DataFrame([
            {
                "Step": name,
                "Component": type(component).__name__
            }
            for name, component in pipeline.steps
        ])

        st.dataframe(
            saved_pipeline_steps,
            hide_index=True,
            use_container_width=True
        )

        st.write(
            "Preprocessing is fitted using training data "
            "rather than the held-out test data to prevent "
            "data leakage. The saved pipeline applies the "
            "same fitted transformations to new properties "
            "before generating predictions."
        )

        st.caption(
            "The displayed components are extracted directly "
            "from the saved machine learning pipeline."
        )

    st.divider()

    # Hyperparameters
    st.subheader("Optimised Hyperparameters")

    parameter_table = hyperparameters.T.reset_index()

    parameter_table.columns = [
        "Hyperparameter", "Selected Value"
    ]

    parameter_table["Hyperparameter"] = (
        parameter_table["Hyperparameter"]
        .str.replace("model__", "", regex=False)
    )

    st.dataframe(
        parameter_table,
        hide_index=True,
        use_container_width=True
    )

    st.write(
        "These parameters were selected using five-fold "
        "cross-validation and grid search optimisation."
    )

    st.divider()

    # Generate predictions using the saved pipeline
    y_pred = pipeline.predict(X_test)

    # Actual vs predicted
    st.subheader("Actual vs Predicted Sale Prices")

    fig, ax = plt.subplots(figsize=(10, 5))

    ax.scatter(
        y_test,
        y_pred,
        alpha=0.6,
        color="steelblue"
    )

    min_price = min(y_test.min(), y_pred.min())
    max_price = max(y_test.max(), y_pred.max())

    ax.plot(
        [min_price, max_price],
        [min_price, max_price],
        color="red",
        linestyle="--",
        label="Perfect Prediction"
    )

    ax.set_xlabel("Actual Sale Price ($)")
    ax.set_ylabel("Predicted Sale Price ($)")
    ax.set_title("Actual vs Predicted Test Sale Prices")
    ax.legend()

    fig.tight_layout()
    st.pyplot(fig)
    plt.close(fig)

    st.write(
        "Points closer to the diagonal line represent "
        "more accurate predictions."
    )

    st.divider()

    # Residual analysis
    st.subheader("Residual Analysis")

    residuals = y_test - y_pred

    fig, ax = plt.subplots(figsize=(10, 5))

    ax.scatter(
        y_pred,
        residuals,
        alpha=0.6,
        color="steelblue"
    )

    ax.axhline(
        0,
        color="red",
        linestyle="--"
    )

    ax.set_xlabel("Predicted Sale Price ($)")
    ax.set_ylabel("Residual ($)")
    ax.set_title("Residuals vs Predicted Sale Prices")

    fig.tight_layout()
    st.pyplot(fig)
    plt.close(fig)

    st.write(
        "Residuals represent the difference between actual "
        "and predicted sale prices. Positive residuals indicate "
        "underprediction, while negative residuals indicate "
        "overprediction."
    )

    st.divider()

    # Conclusions
    st.subheader("Model Conclusions and Limitations")

    st.markdown(
        """
        - The final model exceeds the required
          performance target on both datasets.
        - The model explains approximately 89.7% of the
          variation in sale prices on the held-out test dataset.
        - The difference between training and testing
          performance suggests some degree of overfitting.
        - Individual property predictions may differ
          from actual sale prices.
        - The model is based on historical housing data
          from Ames, Iowa.
        - Changes in market conditions and property
          characteristics may affect prediction reliability.
        """
    )

    st.warning(
        "Predicted sale prices are estimates and should "
        "not be treated as guaranteed market valuations "
        "or professional property appraisals."
    )
