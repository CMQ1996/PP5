
# Heritage Housing

## Property Intelligence and Valuation

Heritage Housing is a predictive analytics project designed to help a client understand residential property prices in Ames, Iowa, USA, and estimate the sale prices of four inherited properties.

The project combines exploratory data analysis, statistical analysis, machine learning and an interactive Streamlit dashboard to deliver property market insights and estimated property valuations.

The dashboard enables the client to explore the characteristics associated with higher property prices, review the estimated value of her inherited property portfolio and generate predictions for other residential properties in Ames.

**[View the Live Dashboard](https://heritagehousing-2f027e4a992a.herokuapp.com/)**

**[View the GitHub Repository](https://github.com/CMQ1996/PP5)**

![Heritage Housing Responsive Design](documentation/screenshots/responsive-design.png)

---

## Table of Contents

- [Project Overview](#project-overview)
- [Dataset Content](#dataset-content)
- [Business Requirements](#business-requirements)
- [Project Planning](#project-planning)
  - [Kanban Board](#kanban-board)
- [Hypothesis and Validation](#hypothesis-and-validation)
- [Mapping Business Requirements to Data Visualisations and ML Tasks](#mapping-business-requirements-to-data-visualisations-and-ml-tasks)
- [ML Business Case](#ml-business-case)
- [Data Collection](#data-collection)
- [Data Cleaning](#data-cleaning)
- [Exploratory Data Analysis](#exploratory-data-analysis)
- [Feature Engineering](#feature-engineering)
- [Predictive Modelling](#predictive-modelling)
- [Model Performance](#model-performance)
- [Inherited Property Predictions](#inherited-property-predictions)
- [Dashboard Design](#dashboard-design)
- [Testing](#testing)
- [Business Outcomes](#business-outcomes)
- [Unfixed Bugs](#unfixed-bugs)
- [Project Limitations](#project-limitations)
- [Deployment](#deployment)
  - [Forking the Repository](#forking-the-repository)
  - [Cloning the Repository](#cloning-the-repository)
  - [Local Development](#local-development)
- [Main Data Analysis and Machine Learning Libraries](#main-data-analysis-and-machine-learning-libraries)
- [Credits](#credits)
- [Acknowledgements](#acknowledgements)

---

## Project Overview

The client has inherited four residential properties from a deceased great-grandfather in Ames, Iowa.

Although the client has experience with property prices in her own residential area, she is unfamiliar with the Ames housing market and is concerned that relying on her existing knowledge could result in inaccurate property valuations.

The purpose of this project is to use historical housing data to identify the property characteristics most strongly associated with sale prices and develop a reliable machine learning model capable of estimating residential property values.

The final product is an interactive dashboard that presents analytical findings and property valuations in an accessible, client-focused format.

### Project Objectives

- Identify property characteristics associated with residential sale prices.
- Communicate analytical findings through clear and interactive visualisations.
- Develop a supervised machine learning regression model.
- Achieve an R² score of at least 0.75 on both training and test datasets.
- Estimate the individual and combined sale prices of the four inherited properties.
- Provide an interactive property valuation tool.
- Deploy the completed dashboard to a publicly accessible platform.

### Key Project Results

| Measure | Result |
|---|---:|
| Historical housing records | 1,460 |
| Inherited properties | 4 |
| Original model input features | 21 |
| Features after preprocessing | 37 |
| Selected model | Gradient Boosting Regressor |
| Required R² score | 0.75 |
| Training R² score | 0.9626 |
| Test R² score | 0.8972 |
| Combined estimated portfolio value | $661,288.38 |
| Average estimated property value | $165,322.09 |

The completed model exceeds the agreed performance target on both training and test datasets.

---

## Dataset Content

The dataset was obtained from the publicly available [Code Institute Housing Prices Dataset on Kaggle](https://www.kaggle.com/codeinstitute/housing-prices-data).

The data represents residential properties in Ames, Iowa, and includes information relating to property size, construction year, condition, quality, basement characteristics, garage characteristics and sale price.

The historical dataset contains 1,460 property records and 24 variables, including the target variable, `SalePrice`.

The inherited property dataset contains four property records and 23 variables. Sale prices are not provided because these are the values the machine learning model is required to predict.

### Data Sources

| File | Records | Original Variables | Purpose |
|---|---:|---:|---|
| house_prices_records.csv | 1,460 | 24 | Historical property analysis and model development |
| inherited_houses.csv | 4 | 23 | Inherited property valuations |
| house-metadata.txt | N/A | N/A | Dataset definitions and variable descriptions |

### Data Dictionary

<details>
<summary>View Full Data Dictionary</summary>

| Variable | Description | Units / Values |
|---|---|---|
| 1stFlrSF | First-floor area | Square feet |
| 2ndFlrSF | Second-floor area | Square feet |
| BedroomAbvGr | Bedrooms above ground | Number of bedrooms |
| BsmtExposure | Basement exposure | Gd, Av, Mn, No, None |
| BsmtFinType1 | Basement finish type | GLQ, ALQ, BLQ, Rec, LwQ, Unf, None |
| BsmtFinSF1 | Finished basement area, type 1 | Square feet |
| BsmtUnfSF | Unfinished basement area | Square feet |
| TotalBsmtSF | Total basement area | Square feet |
| GarageArea | Garage size | Square feet |
| GarageFinish | Interior garage finish | Fin, RFn, Unf, None |
| GarageYrBlt | Garage construction year | Year |
| GrLivArea | Above-ground living area | Square feet |
| KitchenQual | Kitchen quality | Ex, Gd, TA, Fa, Po |
| LotArea | Total lot area | Square feet |
| LotFrontage | Street frontage connected to property | Linear feet |
| MasVnrArea | Masonry veneer area | Square feet |
| EnclosedPorch | Enclosed porch area | Square feet |
| OpenPorchSF | Open porch area | Square feet |
| OverallCond | Overall property condition | Rating from 1 to 10 |
| OverallQual | Overall material and finish quality | Rating from 1 to 10 |
| WoodDeckSF | Wood deck area | Square feet |
| YearBuilt | Original construction year | Year |
| YearRemodAdd | Remodel or addition year | Year |
| SalePrice | Residential property sale price | US dollars |

</details>

The historical sale prices range from $34,900 to $755,000, and property construction years range from 1872 to 2010.

`EnclosedPorch` and `WoodDeckSF` were removed during data cleaning due to their high proportions of missing values.

The final model therefore uses 21 original property characteristics.

### Ethical and Privacy Considerations

The dataset is publicly available and contains property characteristics rather than personal client information.

No personal or sensitive information is required by the property valuation tool.

The model is intended to support informed property pricing decisions rather than replace professional property appraisals.

Predicted sale prices are estimates and should not be interpreted as guaranteed market values.

---

## Business Requirements

### Business Requirement 1

The client is interested in discovering how residential property characteristics correlate with sale prices.

The client expects visualisations that demonstrate the relationships between relevant property attributes and sale prices.

This requirement is addressed through exploratory data analysis, correlation analysis, interactive visualisations and the validation of project hypotheses.

### Business Requirement 2

The client is interested in predicting the sale prices of her four inherited properties and other residential properties in Ames, Iowa.

This requirement is addressed through a supervised machine learning regression model and an interactive property valuation dashboard.

The dashboard provides individual inherited property predictions, the combined estimated portfolio value and a property valuation form for generating additional predictions.

### Acceptance Criteria

| Requirement | Acceptance Criteria |
|---|---|
| BR1 | Identify relevant property characteristics associated with sale price |
| BR1 | Provide visualisations demonstrating these relationships |
| BR1 | Communicate findings in an accessible dashboard |
| BR2 | Develop a regression model to predict residential sale prices |
| BR2 | Achieve R² of at least 0.75 on training and test datasets |
| BR2 | Predict the sale price of each inherited property |
| BR2 | Display the combined estimated portfolio value |
| BR2 | Provide interactive property valuation functionality |

---

## Project Planning

The project was organised into five main epics, following the recommended predictive analytics project lifecycle.

| Epic | Main Activities | Status |
|---|---|---|
| Information Gathering and Data Collection | Understand client requirements, collect datasets and inspect data | Completed |
| Data Visualisation, Cleaning and Preparation | Handle missing values, explore relationships and prepare features | Completed |
| Model Training, Optimisation and Validation | Compare models, optimise hyperparameters and evaluate performance | Completed |
| Dashboard Planning, Design and Development | Develop interactive client-facing dashboard pages | Completed |
| Deployment and Release | Deploy to Heroku, test functionality and document the project | Completed |

### Kanban Board

A public GitHub Projects Kanban board was created retrospectively to document completed development activities and track the remaining deployment and release tasks.

The board is organised around the five project epics, with additional tasks covering Heroku deployment, dashboard functional testing, responsive design testing and documentation evidence.

Each issue contains an objective, relevant business requirements, acceptance criteria, supporting evidence and an outcome.

The board uses three status categories:

- **To Do:** Tasks awaiting completion.
- **In Progress:** Tasks currently being completed.
- **Done:** Completed tasks.

The screenshot below shows the completed project board, with all nine issues marked as Done, including all five project epics.

**[View the Heritage Housing Project Board](https://github.com/users/CMQ1996/projects/4/views/1)**

![Heritage Housing Kanban Board](documentation/screenshots/kanban-board.png)

### Notebook Structure

The analytical workflow was divided into six Jupyter notebooks.

| Notebook | Purpose |
|---|---|
| 01_DataCollection.ipynb | Collect and inspect historical and inherited property data |
| 02_DataCleaning.ipynb | Handle missing values and validate cleaned datasets |
| 03_ExploratoryDataAnalysis.ipynb | Explore property prices, correlations and hypotheses |
| 04_FeatureEngineering.ipynb | Prepare features and preprocessing pipelines |
| 05_PredictiveModelling.ipynb | Compare, optimise and evaluate regression models |
| 06_InheritedPropertyPredictions.ipynb | Generate and export inherited property valuations |

Separating the analytical workflow into individual notebooks improves readability, reproducibility and maintainability.

Git and GitHub were used throughout development to maintain version control and record completed stages of the project.

---

## Hypothesis and Validation

Three hypotheses were established to investigate the relationship between residential property characteristics and sale prices.

### Hypothesis 1: Overall Property Quality

Properties with higher overall material and finish quality are associated with higher sale prices.

**Validation Method**

- Calculate the Pearson correlation between `OverallQual` and `SalePrice`.
- Visualise sale price distributions across property quality ratings using a box plot.
- Examine how sale prices change across quality categories.

**Result**

A Pearson correlation coefficient of approximately 0.791 was observed.

The analysis indicates a strong positive association between overall property quality and sale price.

**Conclusion:** Supported by exploratory analysis.

### Hypothesis 2: Above-Ground Living Area

Properties with larger above-ground living areas are associated with higher sale prices.

**Validation Method**

- Calculate the Pearson correlation between `GrLivArea` and `SalePrice`.
- Create a scatter plot to examine the relationship.
- Inspect the distribution and direction of the relationship.

**Result**

A Pearson correlation coefficient of approximately 0.709 was observed.

The analysis indicates a strong positive association between above-ground living area and sale price.

**Conclusion:** Supported by exploratory analysis.

### Hypothesis 3: Construction Year

More recently constructed properties are associated with higher sale prices.

**Validation Method**

- Calculate the Pearson correlation between `YearBuilt` and `SalePrice`.
- Create a scatter plot comparing construction year and sale price.
- Examine the direction and strength of the relationship.

**Result**

A Pearson correlation coefficient of approximately 0.523 was observed.

The analysis indicates a positive association between construction year and sale price.

**Conclusion:** Supported by exploratory analysis.

### Hypothesis Validation Summary

| Hypothesis | Pearson Correlation | Conclusion |
|---|---:|---|
| Higher overall property quality | 0.791 | Supported |
| Larger above-ground living area | 0.709 | Supported |
| More recent construction year | 0.523 | Supported |

<details>
<summary>View Hypothesis Validation Screenshot</summary>

![Hypothesis Validation](documentation/screenshots/hypothesis-validation.png)

</details>

All three hypotheses are supported by the exploratory findings.

These findings describe associations rather than causal relationships. Formal statistical significance testing was not undertaken, and the results should not be interpreted as proof that changing an individual property characteristic will necessarily produce a corresponding change in sale price.

---

## Mapping Business Requirements to Data Visualisations and ML Tasks

### Business Requirement 1

### User Stories

| ID | Business Requirement | User Story | Actions Required |
|---|---|---|---|
| US01 | BR1 | As a property owner, I want to understand historical sale prices so that I can understand the local housing market. | Analyse sale price distributions using histograms and density curves. |
| US02 | BR1 | As a property owner, I want to identify which property characteristics influence sale prices so that I can make informed pricing decisions. | Perform correlation analysis and create scatter plots and box plots for relevant features. |
| US03 | BR1 | As a property owner, I want to understand the evidence behind the analytical findings so that I can make informed decisions. | Investigate project hypotheses and present findings through the dashboard. |
| US04 | BR2 | As a property owner, I want reliable property valuations so that I can make informed selling decisions. | Prepare data, compare regression models, optimise the selected model and evaluate performance against the agreed R² target. |
| US05 | BR2 | As a property owner, I want individual and combined valuations for my four inherited properties so that I can understand the estimated value of my portfolio. | Generate individual predictions, calculate the combined value and display the results. |
| US06 | BR2 | As a property owner, I want to enter the characteristics of other properties so that I can obtain additional sale price estimates. | Implement an interactive prediction form with input validation and the saved machine learning pipeline. |

### Rationale to Map the Business Requirements to the Data Visualisations and ML Tasks


The client requires an understanding of the property characteristics associated with residential sale prices.

| Analytical Task | Visualisation / Method | Business Rationale |
|---|---|---|
| Understand historical sale prices | Histogram and density curve | Demonstrates the distribution of residential property prices |
| Identify numerical relationships | Pearson correlation analysis | Highlights property characteristics associated with sale price |
| Investigate property quality | Box plot | Compares price distributions across quality ratings |
| Investigate living area | Scatter plot | Demonstrates the relationship between property size and sale price |
| Investigate construction year | Scatter plot | Demonstrates the relationship between property age and sale price |
| Investigate categorical characteristics | Box plots | Compares sale prices across kitchen, garage and basement categories |
| Validate hypotheses | Correlation coefficients and visualisations | Provides evidence supporting the analytical findings |
| Communicate results | Interactive Streamlit dashboard | Makes findings accessible to the client |

### Business Requirement 2

The client requires estimated sale prices for inherited properties and other residential properties.

| Machine Learning Task | Method | Business Rationale |
|---|---|---|
| Prepare historical data | Data cleaning and preprocessing | Produces consistent model inputs |
| Identify relevant features | Random Forest feature importance | Investigates the predictive contribution of property characteristics |
| Establish baseline performance | Dummy Regressor | Provides a reference point for model evaluation |
| Compare regression models | Five-fold cross-validation | Identifies a suitable predictive model |
| Optimise the selected model | GridSearchCV | Improves predictive performance |
| Evaluate generalisation | Held-out test dataset | Measures performance on previously unseen records |
| Predict inherited property prices | Saved regression pipeline | Provides individual property valuations |
| Calculate portfolio value | Sum of individual predictions | Supports the client's portfolio pricing decisions |
| Generate additional valuations | Interactive input form | Allows the client to estimate other property prices |

---

## ML Business Case

### Business Objective

The objective is to support the client in making informed decisions regarding the sale of her four inherited properties.

A predictive model provides an evidence-based estimate of property value using historical housing characteristics and sale prices from Ames, Iowa.

### Machine Learning Task

This project uses supervised machine learning to solve a regression problem.

The target variable is `SalePrice`, which represents a continuous numerical value in US dollars.

### Model Inputs

The model accepts 21 numerical and categorical property characteristics, including:

- Property quality and condition.
- Above-ground living area.
- Floor areas.
- Basement characteristics.
- Garage characteristics.
- Kitchen quality.
- Lot characteristics.
- Construction and remodelling years.

### Model Output

The model returns an estimated residential property sale price in US dollars.

For the inherited portfolio, individual property predictions are combined to calculate the estimated total portfolio value.

### Performance Criteria

The agreed minimum performance requirement is an R² score of 0.75 on both the training and test datasets.

Mean Absolute Error (MAE) and Root Mean Squared Error (RMSE) are also evaluated to provide additional information about prediction errors.

### Business Benefits

- Provides an evidence-based starting point for property valuations.
- Reduces reliance on assumptions derived from unfamiliar housing markets.
- Identifies property characteristics associated with higher sale prices.
- Supports comparison of the inherited properties.
- Enables repeatable property valuations through an interactive dashboard.

### Business Risks

The model relies on historical housing data and does not incorporate current market conditions, inflation, neighbourhood-specific information or individual property inspections.

The client should use predictions alongside current market research and professional property advice.

---

## Data Collection

Data collection was completed in `01_DataCollection.ipynb`.

The historical housing dataset, inherited property dataset and associated metadata were obtained from Kaggle.

Initial data inspection included:

- Dataset dimensions.
- Variable names and data types.
- Descriptive statistics.
- Missing value analysis.
- Duplicate record checks.
- Inspection of the dataset metadata.
- Comparison of historical and inherited property variables.

The historical dataset contained 1,460 records and 24 variables.

The inherited dataset contained four records and 23 variables.

No duplicate records were identified in the historical dataset.

The initial inspection established the data cleaning and preprocessing requirements for subsequent notebooks.

---

## Data Cleaning

Data cleaning was completed in `02_DataCleaning.ipynb`.

The purpose of this stage was to improve data consistency, address missing values and prepare separate datasets for exploratory analysis and machine learning.

### Missing Value Analysis

| Variable | Missing Values | Percentage |
|---|---:|---:|
| EnclosedPorch | 1,324 | 90.68% |
| WoodDeckSF | 1,305 | 89.38% |
| LotFrontage | 259 | 17.74% |
| GarageFinish | 235 | 16.10% |
| BsmtFinType1 | 145 | 9.93% |
| BedroomAbvGr | 99 | 6.78% |
| 2ndFlrSF | 86 | 5.89% |
| GarageYrBlt | 81 | 5.55% |
| BsmtExposure | 38 | 2.60% |
| MasVnrArea | 8 | 0.55% |

### Feature Removal

`EnclosedPorch` and `WoodDeckSF` were removed from both datasets because approximately 90% of their values were missing.

Replacing these missing values with zero would have introduced an unsupported assumption that missing values represented the absence of the corresponding property feature.

Removing these variables reduced the number of original model inputs from 23 to 21.

### Structural Missing Values

Where the absence of a property feature could be established from another variable, missing values were treated according to the property structure.

For properties without a garage:

- `GarageFinish` was assigned the category `None`.
- `GarageYrBlt` was assigned zero.

For properties without a basement:

- `BsmtExposure` was assigned the category `None`.
- `BsmtFinType1` was assigned the category `None`.

This approach distinguishes the confirmed absence of a property feature from an unknown value.

### Statistical Missing Value Treatment

For exploratory analysis:

- Numerical missing values were replaced using median imputation.
- Categorical missing values were replaced using the most frequent category.

For machine learning:

- Remaining statistical missing values were retained in the cleaned modelling dataset.
- Imputation was performed inside the machine learning preprocessing pipeline.
- Imputation parameters were learned from training data rather than the held-out test data.

This approach reduces the risk of data leakage during model development.

### Cleaned Data Outputs

| File | Purpose |
|---|---|
| house_prices_cleaned.csv | Historical modelling data with remaining statistical missing values |
| house_prices_eda.csv | Fully imputed dataset for exploratory analysis |
| inherited_houses_cleaned.csv | Cleaned inherited property data |

The final cleaned historical datasets contain 1,460 records and 22 variables, including the target variable.

The cleaned inherited dataset contains four records and 21 variables.

No missing target values were identified.

---

## Exploratory Data Analysis

Exploratory data analysis was completed in `03_ExploratoryDataAnalysis.ipynb`.

The purpose of this stage was to address Business Requirement 1 and establish an understanding of the characteristics associated with residential property sale prices.

### Sale Price Distribution

A histogram with a density curve was used to investigate the distribution of historical residential sale prices.

The distribution demonstrates that property prices are concentrated within lower and middle price ranges, with fewer properties in the highest price ranges.

<details>
<summary>View Sale Price Distribution</summary>

![Sale Price Distribution](documentation/screenshots/market-insights.png)

</details>

### Numerical Correlation Analysis

Pearson correlation coefficients were calculated between numerical property characteristics and the target variable.

The strongest positive relationships included:

- Overall property quality.
- Above-ground living area.
- Garage area.
- Total basement area.
- First-floor area.
- Construction year.
- Remodelling year.

Overall property quality and above-ground living area demonstrated particularly strong positive relationships with sale price.

<details>
<summary>View Correlation Analysis</summary>

![Correlation Analysis](documentation/screenshots/correlation-analysis.png)

</details>

### Numerical Feature Analysis

Scatter plots were used to investigate relationships between continuous property characteristics and sale prices.

Box plots were used for ordinal quality ratings to compare price distributions across different quality levels.

### Categorical Feature Analysis

The following categorical variables were investigated using box plots:

- Basement exposure.
- Basement finish type.
- Garage finish.
- Kitchen quality.

These visualisations provide additional insight into how sale price distributions vary across different property characteristics.

### Interactive Analysis

The findings were incorporated into the Market Insights dashboard page.

The client can select individual property characteristics and explore their relationship with sale price.

<details>
<summary>View Interactive Feature Analysis</summary>

![Interactive Feature Analysis](documentation/screenshots/interactive-feature-analysis.png)

</details>

---

## Feature Engineering

Feature engineering was completed in `04_FeatureEngineering.ipynb`.

### Feature and Target Separation

The target variable, `SalePrice`, was separated from the property characteristics.

The resulting feature dataset contained 21 original variables:

- 17 numerical variables.
- 4 categorical variables.

### Train-Test Split

The historical dataset was divided into training and test datasets using an 80:20 split with a random state of 42.

| Dataset | Records | Percentage |
|---|---:|---:|
| Training | 1,168 | 80% |
| Test | 292 | 20% |
| Total | 1,460 | 100% |

The test dataset was reserved for final model evaluation.

### Numerical Preprocessing

Numerical missing values were handled using `SimpleImputer` with the median strategy.

Median imputation was selected because it is less sensitive to extreme values than mean imputation.

### Categorical Preprocessing

Categorical missing values were handled using `SimpleImputer` with the most frequent strategy.

Categorical variables were then transformed using `OneHotEncoder`.

The encoder was configured with `handle_unknown="ignore"` to prevent errors when encountering previously unseen categories.

### Preprocessing Pipeline

A Scikit-learn `ColumnTransformer` was used to combine numerical and categorical preprocessing.

The preprocessing stage transformed the 21 original input variables into 37 model features.

The preprocessing pipeline was fitted using training data and subsequently applied to test and inherited property data.

### Feature Importance

A Random Forest Regressor was used to investigate feature importance.

Overall property quality and above-ground living area demonstrated the highest feature importance.

Other influential features included total basement area and second-floor area.

Feature importance was used to investigate predictive relevance rather than establish causal relationships.

### Feature Selection

Feature selection was subsequently evaluated within the model development workflow.

A model using all available transformed features achieved a cross-validation R² score of approximately 0.8551.

A feature selection approach achieved approximately 0.8511.

As feature selection did not improve cross-validation performance, all available transformed features were retained for the final model.

### Processed Data Outputs

The following datasets were exported for model development:

- `X_train.csv`
- `X_test.csv`
- `y_train.csv`
- `y_test.csv`
- `X_inherited.csv`

These datasets retain the original input features before statistical imputation and categorical encoding, allowing preprocessing to remain inside the machine learning pipeline.

---

## Predictive Modelling

Predictive modelling was completed in `05_PredictiveModelling.ipynb`.

### Baseline Model

A `DummyRegressor` using the mean strategy was established as a baseline.

The baseline provided a reference point against which the predictive performance of more advanced regression models could be compared.

### Model Comparison

The following regression algorithms were evaluated:

| Model | Purpose |
|---|---|
| Dummy Regressor | Establish baseline performance |
| Linear Regression | Evaluate a linear relationship between features and sale price |
| Random Forest Regressor | Evaluate an ensemble of decision trees |
| Gradient Boosting Regressor | Evaluate sequential ensemble learning |

Five-fold cross-validation was used to compare the models.

The cross-validation procedure used shuffled folds and a random state of 42.

The Gradient Boosting Regressor achieved the strongest cross-validation R² score among the evaluated candidate models and was selected for optimisation.

### Hyperparameter Optimisation

GridSearchCV was used to optimise the selected Gradient Boosting Regressor.

The following hyperparameters were investigated:

| Hyperparameter | Values Evaluated |
|---|---|
| n_estimators | 100, 200, 300 |
| learning_rate | 0.05, 0.1 |
| max_depth | 2, 3, 4 |
| subsample | 0.8, 1.0 |

A total of 36 hyperparameter combinations were evaluated using five-fold cross-validation, resulting in 180 model fits.

### Selected Hyperparameters

| Hyperparameter | Selected Value |
|---|---:|
| n_estimators | 300 |
| learning_rate | 0.1 |
| max_depth | 2 |
| subsample | 1.0 |

### Optimisation Results

| Model Configuration | Cross-Validation R² |
|---|---:|
| Initial Gradient Boosting Regressor | 0.8551 |
| Optimised Gradient Boosting Regressor | 0.8684 |

Hyperparameter optimisation improved the cross-validation R² score by approximately 0.0133.

### Final Machine Learning Pipeline

The final pipeline combines preprocessing and prediction into a single reusable object.

The pipeline performs the following operations:

1. Receives the 21 original property characteristics.
2. Applies median imputation to numerical variables.
3. Applies most frequent imputation to categorical variables.
4. Applies one-hot encoding to categorical variables.
5. Combines the transformed features.
6. Generates a sale price prediction using the optimised Gradient Boosting Regressor.

<details>
<summary>View Machine Learning Pipeline Diagram</summary>

![Machine Learning Pipeline](documentation/screenshots/ml-pipeline.png)

</details>

The complete fitted pipeline was exported using Joblib, allowing the dashboard to generate predictions without retraining the model.

### Model Outputs

| File | Purpose |
|---|---|
| house_price_pipeline.pkl | Complete fitted preprocessing and regression pipeline |
| model_performance.csv | Training and test performance metrics |
| model_features.csv | Original model input feature names |
| best_hyperparameters.csv | Selected model hyperparameters |

The exported pipeline was reloaded and its predictions were compared with the original model predictions to verify successful serialisation.

---

## Model Performance

The final model was evaluated using the training dataset and the held-out test dataset.

### Evaluation Metrics

**R² Score**

Measures the proportion of variation in the target variable explained by the model.

**Mean Absolute Error (MAE)**

Measures the average absolute difference between actual and predicted sale prices.

**Root Mean Squared Error (RMSE)**

Measures prediction error while assigning greater weight to larger errors.

### Final Performance Results

| Metric | Training Dataset | Test Dataset |
|---|---:|---:|
| R² | 0.9626 | 0.8972 |
| MAE | $10,835.80 | $17,529.52 |
| RMSE | $14,935.93 | $28,077.01 |

<details>
<summary>View Model Performance Screenshot</summary>

![Model Reliability](documentation/screenshots/model-reliability.png)

</details>

### Business Performance Target

The agreed minimum R² score was 0.75 on both datasets.

| Dataset | Required R² | Achieved R² | Result |
|---|---:|---:|---|
| Training | 0.75 | 0.9626 | Passed |
| Test | 0.75 | 0.8972 | Passed |

The final model exceeds the agreed performance target on both datasets.

The test R² score indicates that approximately 89.72% of the variation in sale prices within the held-out test dataset is explained by the model.

This should not be interpreted as a percentage prediction accuracy.

The test MAE indicates that predictions differ from actual sale prices by approximately $17,529.52 on average in absolute terms.

### Actual vs Predicted Sale Prices

Actual versus predicted scatter plots were generated for both the training and test datasets in Notebook 05 to evaluate the relationship between observed and predicted sale prices.

The training plot demonstrates how closely the model fits the training data, while the test plot evaluates predictive performance on previously unseen data.

The screenshot below displays the test dataset evaluation.

A diagonal reference line represents perfect predictions.

<details>
<summary>View Actual vs Predicted Sale Prices</summary>

![Actual vs Predicted Sale Prices](documentation/screenshots/actual-vs-predicted.png)

</details>

### Residual Analysis

Residual analysis was used to investigate the differences between actual and predicted sale prices.

A residual plot provides insight into the distribution of prediction errors and highlights the presence of larger individual errors.

<details>
<summary>View Residual Analysis</summary>

![Residual Analysis](documentation/screenshots/residual-analysis.png)

</details>

### Model Evaluation Conclusion

The final model demonstrates strong predictive performance on the held-out dataset and exceeds the agreed business performance requirement.

The difference between training and test R² scores is approximately 0.0654, suggesting some degree of overfitting.

However, the held-out test performance remains substantially above the agreed minimum threshold.

The model is suitable for providing indicative residential property valuations within the scope of the historical dataset.

---

## Inherited Property Predictions

Inherited property predictions were generated in `06_InheritedPropertyPredictions.ipynb`.

The four inherited property records were processed using the saved machine learning pipeline.

The inherited property features were validated against the original model input features before generating predictions.

### Individual Property Valuations

| Property | Estimated Sale Price |
|---|---:|
| House 1 | $133,311.42 |
| House 2 | $172,635.22 |
| House 3 | $175,217.15 |
| House 4 | $180,124.58 |
| **Combined Estimated Value** | **$661,288.38** |

### Portfolio Summary

| Measure | Result |
|---|---:|
| Number of inherited properties | 4 |
| Combined estimated sale price | $661,288.38 |
| Average estimated sale price | $165,322.09 |
| Highest estimated property value | $180,124.58 |
| Lowest estimated property value | $133,311.42 |

The combined value was calculated using the full-precision predictions before rounding to two decimal places. Consequently, the sum of the individually displayed values differs from the displayed combined total by one cent.

<details>
<summary>View Inherited Property Portfolio</summary>

![Inherited Property Portfolio](documentation/screenshots/inherited-portfolio.png)

</details>

House 4 has the highest estimated sale price, while House 1 has the lowest estimated sale price.

The individual and combined valuations provide the client with an evidence-based starting point for considering the sale of the inherited properties.

### Prediction Outputs

The following files were exported:

- `inherited_property_predictions.csv`
- `prediction_summary.csv`

These files are loaded by the dashboard to display the inherited property valuations.

---

## Dashboard Design

The dashboard was developed using Streamlit and designed to present analytical findings and property valuations in a professional, accessible and client-focused format.

The dashboard consists of six pages:

1. Overview.
2. Market Insights.
3. Inherited Portfolio.
4. Property Valuation.
5. Property Price Drivers.
6. Model Reliability.

Navigation is provided through a sidebar, allowing the client to move between pages without requiring technical knowledge.

### Design Objectives

- Present important business information prominently.
- Use clear and consistent page titles.
- Display monetary values using US dollar formatting.
- Provide readable charts and tables.
- Use descriptive property labels rather than technical variable names where appropriate.
- Separate technical information from the primary client-facing content.
- Support desktop, tablet and mobile viewing.
- Provide clear guidance and feedback when generating property valuations.

### Page 1: Overview

The Overview page introduces the project and presents the most important portfolio information.

The page includes:

- Combined estimated portfolio value.
- Number of inherited properties.
- Average estimated property value.
- Interactive horizontal bar chart comparing inherited property valuations.
- Historical dataset summary.
- Number of model input features.
- Client objectives.
- Agreed machine learning performance target.
- Introductions to the remaining dashboard pages.
- Property valuation disclaimer.

Additional information about the dataset and client objectives is available through an expandable section.

<details>
<summary>View Overview and Client Objectives Screenshots</summary>

![Dashboard Overview](documentation/screenshots/overview.png)

![Client Objectives](documentation/screenshots/client-objectives.png)

</details>

**Business Requirements Addressed:** BR1 and BR2.

### Page 2: Market Insights

The Market Insights page presents the findings of the exploratory data analysis.

The page includes:

- An optional historical dataset preview.
- Historical sale price distribution.
- Numerical correlation analysis.
- Interactive property feature selection.
- Scatter plots for numerical relationships.
- Box plots for categorical and ordinal relationships.
- Explanations of key analytical findings.

The interactive feature selector allows the client to explore individual property characteristics and their relationship with sale price.

<details>
<summary>View Market Insights Screenshot</summary>

![Market Insights](documentation/screenshots/market-insights.png)

</details>

**Business Requirement Addressed:** BR1.

### Page 3: Inherited Portfolio

The Inherited Portfolio page presents the estimated sale prices of the four inherited properties.

The page includes:

- Combined estimated portfolio value.
- Average estimated property value.
- Number of inherited properties.
- Individual property valuations.
- Property comparison chart.
- Expandable property characteristics comparison.
- Identification of the highest and lowest estimated property values.
- Valuation disclaimer.

The property comparison table displays all 21 original model input characteristics alongside the estimated sale price for each inherited property.

<details>
<summary>View Inherited Portfolio and Property Characteristics</summary>

![Inherited Property Portfolio](documentation/screenshots/inherited-portfolio.png)

![Property Characteristics Comparison](documentation/screenshots/property-characteristics.png)

</details>

**Business Requirement Addressed:** BR2.

### Page 4: Property Valuation

The Property Valuation page allows the client to generate an estimated sale price for another residential property.

The page includes:

- Interactive property valuation form.
- Numerical inputs for property measurements and ratings.
- Dropdown menus for categorical property characteristics.
- Default values derived from the historical dataset.
- Input ranges based on historical property values.
- Validation of selected relationships between property characteristics.
- Prediction button.
- Estimated sale price.
- Expandable submitted property details.
- Valuation disclaimer.

The form uses the saved machine learning pipeline to generate predictions from the submitted property characteristics.

<details>
<summary>View Property Valuation Form and Successful Prediction</summary>

![Property Valuation Form](documentation/screenshots/property-valuation.png)

![Successful Property Prediction](documentation/screenshots/successful-prediction.png)

</details>

The dashboard generates predictions without retraining the model.

**Business Requirement Addressed:** BR2.

### Page 5: Property Price Drivers

The Property Price Drivers page communicates the main analytical findings in a client-focused format.

The page includes:

- Correlation metrics for the three investigated property characteristics.
- Property quality box plot.
- Above-ground living area scatter plot.
- Construction year scatter plot.
- Explanations of key findings.
- Practical interpretation of the results.
- Expandable hypothesis validation section.

<details>
<summary>View Property Price Drivers Screenshot</summary>

![Property Price Drivers](documentation/screenshots/property-price-drivers.png)

</details>

The hypothesis validation section provides additional analytical evidence without interrupting the primary client-facing presentation.

**Business Requirement Addressed:** BR1.

### Page 6: Model Reliability

The Model Reliability page provides transparency regarding the development and performance of the predictive model.

The page includes:

- Selected regression model.
- Training and test dataset sizes.
- Cross-validation methodology.
- Training and test R² scores.
- Agreed performance target.
- MAE and RMSE results.
- Performance comparison chart.
- Machine learning pipeline diagram.
- Preprocessing and model component descriptions.
- Selected hyperparameters.
- Actual versus predicted sale price visualisation.
- Residual analysis.
- Model limitations and conclusions.

<details>
<summary>View Model Reliability Screenshot</summary>

![Model Reliability](documentation/screenshots/model-reliability.png)

</details>

Technical pipeline information is presented within an expandable section to maintain a clear dashboard layout.

**Business Requirement Addressed:** BR2.

### Dashboard Design Improvements

The dashboard design was refined throughout development in response to functional and visual testing.

| Area | Improvement |
|---|---|
| Navigation | Introduced descriptive, client-focused page names |
| Overview | Prioritised portfolio valuations and important business information |
| Dataset Information | Added dataset summary and client objectives |
| Market Insights | Replaced technical dropdown labels with descriptive property names |
| Property Valuation | Replaced abbreviated categorical options with readable descriptions |
| Prediction Details | Used an expandable section to prevent unnecessary form reruns |
| Inherited Portfolio | Added side-by-side property characteristics comparison |
| Hypothesis Validation | Presented findings as property price drivers with expandable analytical details |
| Model Reliability | Added a visual machine learning pipeline and component descriptions |
| Responsive Design | Improved sidebar behaviour and monetary metric readability on smaller screens |

These improvements were implemented to make the dashboard more accessible to a non-technical client while retaining the analytical detail required by the project.

---

## Testing

Testing was undertaken throughout the project to verify data quality, model performance, dashboard functionality and deployment.

### Data Validation Testing

<details>
<summary>View Data Validation Test Results</summary>

| Test | Expected Result | Result |
|---|---|---|
| Historical dataset dimensions | 1,460 records and 24 original variables | Pass |
| Inherited dataset dimensions | 4 records and 23 original variables | Pass |
| Duplicate record inspection | No duplicate historical records | Pass |
| Missing target values | No missing sale prices | Pass |
| High-missingness feature removal | EnclosedPorch and WoodDeckSF removed | Pass |
| Cleaned feature consistency | Historical and inherited features match | Pass |
| Exploratory dataset completeness | No remaining missing values | Pass |
| Training and test split | 1,168 training and 292 test records | Pass |
| Preprocessed feature dimensions | 37 transformed features | Pass |
| Preprocessed dataset completeness | No remaining missing values | Pass |

</details>

### Machine Learning Testing

<details>
<summary>View Machine Learning Test Results</summary>

| Test | Expected Result | Result |
|---|---|---|
| Baseline model | Baseline performance established | Pass |
| Model comparison | Regression models evaluated using cross-validation | Pass |
| Feature selection evaluation | Feature configurations compared | Pass |
| Hyperparameter optimisation | Best model configuration identified | Pass |
| Training R² | At least 0.75 | Pass |
| Test R² | At least 0.75 | Pass |
| Model serialisation | Saved pipeline loads successfully | Pass |
| Prediction consistency | Reloaded model reproduces original predictions | Pass |
| Inherited property input validation | Model feature names and order match | Pass |
| Inherited predictions | Four finite, positive predictions generated | Pass |
| Portfolio summary | Combined and average values calculated correctly | Pass |

</details>

### Dashboard Functional Testing

<details>
<summary>View Dashboard Functional Test Results</summary>

| Page / Feature | Expected Behaviour | Result |
|---|---|---|
| Overview | Portfolio metrics display correctly | Pass |
| Overview | Dataset summary and client objectives display correctly | Pass |
| Overview | Property comparison chart renders | Pass |
| Market Insights | Historical dataset preview functions | Pass |
| Market Insights | Sale price distribution renders | Pass |
| Market Insights | Correlation analysis renders | Pass |
| Market Insights | Feature selector updates the visualisation | Pass |
| Market Insights | Scatter plots and box plots display correctly | Pass |
| Inherited Portfolio | Four individual valuations display correctly | Pass |
| Inherited Portfolio | Combined and average valuations display correctly | Pass |
| Inherited Portfolio | Property comparison table displays all four properties | Pass |
| Property Valuation | All 21 input fields are available | Pass |
| Property Valuation | Categorical options display readable descriptions | Pass |
| Property Valuation | Valid input generates a prediction | Pass |
| Property Valuation | Changing property characteristics updates the prediction | Pass |
| Property Valuation | Invalid input combinations are rejected | Pass |
| Property Valuation | Prediction details expand without losing the prediction | Pass |
| Property Price Drivers | Correlation metrics and visualisations render | Pass |
| Property Price Drivers | Hypothesis validation section expands correctly | Pass |
| Model Reliability | Performance metrics display correctly | Pass |
| Model Reliability | Machine learning pipeline diagram renders | Pass |
| Model Reliability | Hyperparameter information displays correctly | Pass |
| Model Reliability | Actual versus predicted plot renders | Pass |
| Model Reliability | Residual plot renders | Pass |
| Navigation | All six pages are accessible | Pass |

</details>

### Property Valuation Input Validation

The property valuation form includes validation rules to prevent selected inconsistent property characteristics from being submitted to the model.

<details>
<summary>View Property Valuation Input Validation Test Results</summary>

| Test Scenario | Expected Result | Result |
|---|---|---|
| Default property inputs | Generate a valid prediction | Pass |
| Increase overall property quality | Prediction changes | Pass |
| Floor areas exceed above-ground living area | Display validation error | Pass |
| Finished and unfinished basement areas exceed total basement area | Display validation error | Pass |
| Remodelling year precedes construction year | Display validation error | Pass |
| Numerical value exceeds permitted historical range | Prevent invalid input | Pass |
| Expand submitted property details | Prediction remains visible | Pass |

</details>

The default property inputs generated an estimated sale price of approximately $151,043.40 during testing.

An example of the validation feedback is shown in the expandable screenshot below.

<details>
<summary>View Input Validation Screenshot</summary>

![Property Valuation Input Validation](documentation/screenshots/input-validation.png)

</details>

Where a property has no garage or basement, the application also adjusts the relevant structural input values to represent the absence of those features.

### Responsive Design Testing

The dashboard was inspected using desktop and smaller browser viewports, including tablet and mobile device simulations.

Responsive testing identified two areas requiring improvement:

- The expanded navigation sidebar occupied too much space on smaller screens.
- Large monetary values were truncated within metric cards at certain tablet widths.

The sidebar behaviour and Overview page metric layout were updated to address these issues.

| Viewport | Overview Test | Result |
|---|---|---|
| Desktop | Portfolio metrics and chart display correctly | Pass |
| iPad Pro | Monetary values remain readable | Pass |
| iPad Mini | Monetary values remain readable | Pass |
| Mobile | Metric cards stack vertically and remain readable | Pass |

The final responsive checks confirmed that the Overview page displays complete monetary values across the tested viewports.

<details>
<summary>View Mobile and Responsive Design Screenshots</summary>

![Mobile Dashboard View](documentation/screenshots/mobile-view.png)

![Responsive Dashboard Showcase](documentation/screenshots/responsive-design.png)

</details>

Responsive inspection was performed using browser developer tools and the Am I Responsive website.

### Code and Dependency Testing

Python syntax checks were performed using:

    python -m compileall -q app.py app_pages/

No syntax errors were reported.

Dependency compatibility was checked using:

    python -m pip check

No broken requirements were reported.

The saved machine learning pipeline was also loaded successfully within the application environment.

### Deployment Testing

Following deployment to Heroku, the live application was manually tested.

<details>
<summary>View Live Deployment Test Results</summary>

| Test | Result |
|---|---|
| Heroku deployment completes successfully | Pass |
| Overview dataset summary and objectives display | Pass |
| Market Insights interactive charts function | Pass |
| Inherited Portfolio comparison table displays | Pass |
| Property Valuation generates a default prediction | Pass |
| Property Price Drivers displays hypothesis validation | Pass |
| Model Reliability displays performance metrics and pipeline | Pass |
| All six navigation options function | Pass |
| Browser refresh works | Pass |
| Sidebar collapses correctly | Pass |
| Sidebar reopens correctly | Pass |
| Application remains usable at a narrower browser width | Pass |
| No application errors observed during final live checks | Pass |

</details>

All 13 final live deployment checks passed.

Additional responsive improvements were subsequently deployed and the Overview page was rechecked across the selected viewports.

---

## Business Outcomes

### Business Requirement 1: Achieved

The project identified the property characteristics most strongly associated with residential sale prices.

Overall property quality, above-ground living area and construction year demonstrated positive relationships with sale price.

The findings are communicated through interactive visualisations, correlation analysis and the Property Price Drivers dashboard page.

All three project hypotheses were supported by exploratory analysis.

### Business Requirement 2: Achieved

The project developed a supervised machine learning regression model capable of estimating residential property sale prices.

The final Gradient Boosting Regressor achieved:

- Training R² of 0.9626.
- Test R² of 0.8972.

Both results exceed the agreed minimum performance requirement of 0.75.

The combined estimated sale price of the four inherited properties is $661,288.38.

The client can also generate additional property valuations using the interactive Property Valuation page.

### Final Acceptance Criteria

| Acceptance Criterion | Outcome |
|---|---|
| Identify property characteristics associated with sale price | Achieved |
| Provide relevant analytical visualisations | Achieved |
| Develop an interactive dashboard | Achieved |
| Develop a residential property regression model | Achieved |
| Achieve training R² of at least 0.75 | Achieved |
| Achieve test R² of at least 0.75 | Achieved |
| Predict the four inherited property sale prices | Achieved |
| Calculate the combined portfolio value | Achieved |
| Provide interactive property valuation functionality | Achieved |
| Deploy the dashboard to a publicly accessible platform | Achieved |

Both primary business requirements have been addressed.

The dashboard provides the client with an evidence-based starting point for understanding the Ames housing market and making informed property pricing decisions.

---

## Unfixed Bugs

No outstanding functional bugs were identified during the final manual dashboard and deployment testing.

Several issues identified during development were resolved before the final release.

| Issue Identified | Resolution |
|---|---|
| Dependency incompatibility involving NumPy and PyArrow | Installed a compatible PyArrow version |
| Prediction disappeared when additional details were requested | Replaced the rerun-triggering control with an expandable section |
| Technical categorical abbreviations reduced usability | Introduced descriptive category labels |
| Expanded sidebar reduced available space on smaller screens | Updated responsive sidebar behaviour |
| Monetary values were truncated on tablet viewports | Improved responsive metric card styling |

### Framework Considerations

Streamlit uses a script rerun model when users interact with certain widgets.

Forms and expandable sections were used where appropriate to maintain a predictable interaction flow.

The dashboard also relies on Streamlit's layout system, which provides less control over responsive behaviour than a fully custom front-end application.

Responsive adjustments were introduced to address the layout issues identified during testing.

The absence of observed functional bugs does not guarantee that all possible input combinations or device configurations have been tested.

---

## Project Limitations

### Historical Data

The model was developed using historical housing data.

It does not incorporate current market conditions, inflation, interest rates or recent changes in residential property demand.

Predictions should therefore be interpreted within the context of the historical dataset.

### Geographical Scope

The model was developed using property data from Ames, Iowa.

Its performance has not been established for other geographical locations.

### Available Property Characteristics

The model is limited to the property characteristics included in the dataset.

Additional factors such as precise neighbourhood location, local amenities, recent comparable sales and detailed property inspection findings may influence actual market values.

### Missing Values

Statistical imputation was required for several variables.

Although preprocessing was performed within the machine learning pipeline, imputed values may not fully represent the original missing property characteristics.

### Prediction Errors

The model demonstrates strong overall predictive performance, but individual predictions may differ substantially from actual sale prices.

The test MAE of approximately $17,529.52 illustrates the uncertainty associated with individual valuations.

### Correlation and Causation

The exploratory findings identify statistical associations.

They do not establish that changing a particular property characteristic will directly cause a corresponding increase in sale price.

### Input Validation

The property valuation tool validates numerical ranges and selected relationships between property characteristics.

It does not represent a complete structural or professional property inspection system.

### Future Improvements

Potential future improvements include:

- Incorporating more recent residential property sales.
- Including neighbourhood and location-specific characteristics.
- Investigating additional regression algorithms.
- Providing prediction intervals to communicate valuation uncertainty.
- Expanding automated testing coverage.
- Extending input validation to additional property relationships.

These improvements are outside the scope of the completed project.

---

## Deployment

### Live Application

The completed dashboard is deployed on Heroku.

**Live URL:** https://heritagehousing-2f027e4a992a.herokuapp.com/

### Heroku Deployment

The application was deployed using the GitHub repository and Heroku's GitHub deployment integration.

The deployment configuration includes:

| File | Purpose |
|---|---|
| requirements.txt | Python application dependencies |
| .python-version | Specifies the Python 3.12 runtime |
| Procfile | Defines the application startup process |
| setup.sh | Streamlit deployment configuration |
| .slugignore | Excludes unnecessary files from deployment |
| app.py | Main Streamlit application entry point |
| app_pages/ | Individual Streamlit dashboard page modules |
| src/prediction.py | Auxiliary functions for loading the trained model, loading prediction data and generating sale price predictions |

The project uses `.python-version` to specify Python 3.12 instead of the legacy `runtime.txt` configuration file.

The dashboard pages are organised within `app_pages/`, while auxiliary prediction functions are maintained separately within `src/` to improve code organisation and maintainability.

### Deployment Steps

<details>
<summary>View Heroku Deployment Instructions</summary>

1. Log in to Heroku.
2. Create a new Heroku application.
3. Open the Deploy tab.
4. Select GitHub as the deployment method.
5. Search for the `CMQ1996/PP5` repository.
6. Connect the GitHub repository to the Heroku application.
7. Select the `main` branch.
8. Deploy the branch.
9. Monitor the build and deployment logs.
10. Open the deployed application.
11. Verify dashboard navigation, visualisations and property predictions.

</details>

The application uses the exported machine learning pipeline and analytical output files stored within the repository.

The model does not require retraining during deployment or when the client generates a prediction.

<details>
<summary>View Successful Heroku Deployment Screenshot</summary>

![Successful Heroku Deployment](documentation/screenshots/heroku-deployment.png)

</details>

### Forking the Repository

Forking the repository allows users to create their own copy of the project within their GitHub account without modifying the original repository.

<details>
<summary>View Forking Instructions</summary>

1. Log in to GitHub.
2. Navigate to the [Heritage Housing GitHub repository](https://github.com/CMQ1996/PP5).
3. Click the **Fork** button in the top-right corner of the repository page.
4. Select your GitHub account as the repository owner.
5. Choose a repository name or retain the existing name.
6. Click **Create fork**.

A copy of the repository will be created within your GitHub account, allowing you to explore, modify and develop the project independently.

</details>

### Cloning the Repository

Cloning allows users to download a local copy of the repository.

<details>
<summary>View Cloning Instructions</summary>

1. Navigate to the original repository or your forked repository on GitHub.
2. Click the green **Code** button.
3. Select HTTPS and copy the repository URL.
4. Open a terminal in your preferred development environment.
5. Run the following command using the copied repository URL:

```bash
git clone https://github.com/CMQ1996/PP5.git
```

If cloning a forked repository, replace the URL with the URL of your own fork.

</details>

### Local Development

The project can also be run locally or within GitHub Codespaces.

<details>
<summary>View Local Installation and Setup Instructions</summary>

Navigate to the cloned project directory:

```bash
cd PP5
```

If the repository was cloned using a different name, navigate to the corresponding directory instead.

Create a Python virtual environment:

```bash
python -m venv .venv
```

Activate the virtual environment on Linux or macOS:

```bash
source .venv/bin/activate
```

For Windows PowerShell:

```powershell
.venv\Scripts\Activate.ps1
```

Install the required dependencies:

```bash
python -m pip install -r requirements.txt
```

Launch the Streamlit application:

```bash
python -m streamlit run app.py
```

The application is available locally at:

http://localhost:8501

When using GitHub Codespaces, the forwarded port can be opened through the Ports panel.

</details>

### Reproducing the Analytical Workflow

The six Jupyter notebooks should be executed in numerical order.

The raw housing datasets and metadata are required for reproducing the complete analytical workflow.

The notebooks generate cleaned datasets, processed datasets, model performance outputs, the fitted machine learning pipeline and inherited property predictions.

Kaggle authentication credentials should remain private and must not be committed to version control.

---

## Main Data Analysis and Machine Learning Libraries

<details>
<summary>View Libraries and Their Uses</summary>

| Library | Purpose and Example of Use |
|---|---|
| Pandas | Loading CSV files, inspecting datasets, handling missing values and preparing dashboard tables |
| NumPy | Numerical operations, prediction validation and array comparisons |
| Matplotlib | Creating analytical charts and model evaluation visualisations |
| Seaborn | Creating histograms, scatter plots, box plots and property comparison charts |
| Plotly | Creating interactive portfolio visualisations |
| Scikit-learn | Preprocessing, train-test splitting, regression modelling, cross-validation, feature selection, hyperparameter optimisation and evaluation |
| Joblib | Saving and loading the fitted machine learning pipeline |
| Streamlit | Developing the interactive dashboard, navigation, input forms, metric cards and expandable sections |
| PyArrow | Supporting DataFrame rendering and data handling within the dashboard |

</details>

### Development Tools

<details>
<summary>View Development Tools</summary>

| Tool | Purpose |
|---|---|
| Python | Main programming language |
| Jupyter Notebooks | Data analysis and machine learning development |
| Visual Studio Code | Application development and documentation |
| GitHub Codespaces | Cloud development environment |
| Git | Version control |
| GitHub | Source code hosting |
| GitHub Projects | Project planning and Kanban board documentation |
| Heroku | Application deployment |
| Browser Developer Tools | Functional and responsive layout testing |
| Am I Responsive | Responsive dashboard showcase |

</details>

---

## Credits

### Dataset

- [Code Institute Housing Prices Dataset on Kaggle](https://www.kaggle.com/codeinstitute/housing-prices-data) — historical housing records, inherited property data and dataset metadata.

### Project Template and Learning Materials

- [Code Institute Heritage Housing Project Template](https://github.com/Code-Institute-Solutions/milestone-project-heritage-housing-issues) — original project structure, business scenario and project guidance.
- Code Institute Predictive Analytics course materials — guidance on data collection, data cleaning, exploratory analysis, machine learning pipelines, model evaluation and dashboard development.
- [Heritage Housing Reference Project](https://github.com/knutinator/heritage-housing/tree/main) — used as a foundation for this project, providing inspiration for its structure, analytical approach and dashboard development. The approach was adapted and extended to meet the business requirements and design objectives of this project.

### Technical Documentation and Learning Resources

The following documentation and educational resources were used to support learning and development throughout the project:

- [W3Schools](https://www.w3schools.com/) — additional programming guidance and learning resources.
- [DataCamp](https://www.datacamp.com/) — additional learning resources for Python, data analysis and machine learning.
- [Python Documentation](https://docs.python.org/3/)
- [Pandas Documentation](https://pandas.pydata.org/docs/)
- [NumPy Documentation](https://numpy.org/doc/)
- [Scikit-learn Documentation](https://scikit-learn.org/stable/)
- [Matplotlib Documentation](https://matplotlib.org/stable/)
- [Seaborn Documentation](https://seaborn.pydata.org/)
- [Plotly Python Documentation](https://plotly.com/python/)
- [Streamlit Documentation](https://docs.streamlit.io/)
- [Joblib Documentation](https://joblib.readthedocs.io/)
- [Heroku Python Support](https://devcenter.heroku.com/articles/python-support)
- [GitHub Codespaces Documentation](https://docs.github.com/en/codespaces)

### Media

All dashboard screenshots were captured from the Heritage Housing application developed for this project.

The responsive dashboard showcase was created using [Am I Responsive](https://ui.dev/amiresponsive).

Charts and analytical visualisations were generated using the project datasets and Python visualisation libraries.

The Kanban board screenshot was captured from the Heritage Housing GitHub Projects board.

### AI Assistance

OpenAI ChatGPT was used throughout the project for code suggestions and debugging, as well as support with project documentation and development guidance.

---

## Acknowledgements

- Special thanks to Rory Patrick Sheridan for his help, guidance and support throughout the development of this project.
- Thank you to Code Institute for providing the learning materials, project brief and development resources used throughout this project.
