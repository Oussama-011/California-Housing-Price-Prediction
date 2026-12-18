# California Housing Price Prediction

A machine learning regression project that predicts median house values
in California census block groups using demographic, housing, and
geographic features.

## Table of Contents

-   [Project Overview](#project-overview)
-   [Dataset](#dataset)
-   [Project Workflow](#project-workflow)
-   [Data Preprocessing](#data-preprocessing)
-   [Exploratory Data Analysis](#exploratory-data-analysis)
-   [Models](#models)
-   [Model Evaluation](#model-evaluation)
-   [Final Model and Prediction
    Function](#final-model-and-prediction-function)
-   [Repository Structure](#repository-structure)
-   [Installation](#installation)
-   [How to Run](#how-to-run)
-   [Limitations](#limitations)
-   [Technologies](#technologies)

## Project Overview

The goal of this project is to explore the California Housing dataset,
prepare the data, train regression models, and evaluate their ability to
estimate median house values.

Two models are compared:

1.  Linear Regression
2.  Random Forest Regressor

Based on the evaluation results, Random Forest is selected as the final
model.

## Dataset

The project uses the California Housing dataset. Each row represents a
**census block group**, not an individual house.

The dataset contains the following input features:

  -----------------------------------------------------------------------
  Feature                             Description
  ----------------------------------- -----------------------------------
  `MedInc`                            Median household income in the
                                      block group, expressed in units of
                                      \$10,000

  `HouseAge`                          Median house age in years

  `AveRooms`                          Average number of rooms per
                                      household

  `AveBedrms`                         Average number of bedrooms per
                                      household

  `Population`                        Total population of the block group

  `AveOccup`                          Average number of people per
                                      household

  `Latitude`                          Geographic latitude

  `Longitude`                         Geographic longitude
  -----------------------------------------------------------------------

**Target variable:** `MedHouseVal`, the median house value for the block
group. It is expressed in units of \$100,000. For example, a target
value of `2.5` represents approximately `$250,000`.

The dataset's target values are capped at approximately `5.0` (about
\$500,000), so the model cannot learn distinctions above that ceiling.

## Project Workflow

The notebook follows these main stages:

1.  Load and inspect the dataset.
2.  Explore the data using descriptive statistics and visualizations.
3.  Examine feature distributions, relationships, correlations, and
    potential outliers.
4.  Handle selected extreme observations.
5.  Separate the input features from the target variable.
6.  Standardize the input features.
7.  Split the data into training and testing sets.
8.  Train Linear Regression and Random Forest models.
9.  Evaluate and compare model performance.
10. Save the selected model and fitted scaler.
11. Define and test a function for predicting a house value from new
    feature values.

## Data Preprocessing

The original dataset contains 20,640 records and has no missing values,
so no missing-value imputation is required.

The notebook handles selected extreme values as follows:

-   `AveOccup`: observations with values greater than 10 are removed.
-   `AveRooms` and `AveBedrms`: observations above the respective 99th
    percentiles are removed.
-   High `Population` and `MedInc` values are retained because they may
    represent valid areas or values capped by the dataset.
-   The `MedHouseVal` target ceiling is retained because it is part of
    the dataset's characteristics.
-   `HouseAge`, `Latitude`, and `Longitude` are retained.

After this treatment, the working dataset contains **20,364 records and
9 columns** (eight input features and one target).

`StandardScaler` is applied to the eight input features. The target
variable is not scaled, so predictions remain in the original target
units.

The notebook's current workflow fits the scaler before performing the
train-test split. This means the scaler's means and standard deviations
are calculated using the full feature dataset, including the later test
subset. This introduces a small amount of data leakage. For a stricter
evaluation in a future revision, split the data first, fit the scaler
only on `X_train`, and use that fitted scaler to transform both
`X_train` and `X_test`.

The data is split into:

-   Training set: 80% (16,291 records)
-   Testing set: 20% (4,073 records)
-   `random_state=42` for reproducibility

## Exploratory Data Analysis

Exploratory Data Analysis (EDA) is used to understand the dataset before
model training.

The notebook examines:

-   Summary statistics and feature distributions.
-   Histograms and distribution curves.
-   Boxplots for identifying potential outliers.
-   Relationships between selected numerical features.
-   Correlations between variables.
-   Geographic patterns using latitude and longitude.
-   House-value patterns across house-age groups.

One notable relationship is the positive correlation between `MedInc`
and `MedHouseVal` (approximately 0.69), indicating that block groups
with higher median household incomes generally tend to have higher
median house values. Correlation describes association and does not
establish causation.

## Models

### 1. Linear Regression

Linear Regression is used as a baseline model. It estimates the target
using a linear relationship between the input features and the target
variable.

### 2. Random Forest Regressor

Random Forest is an ensemble learning algorithm that combines
predictions from multiple decision trees. It can capture more complex
and nonlinear relationships in the data.

The Random Forest model is configured with:

-   `n_estimators=100`
-   `random_state=42`

## Model Evaluation

The models are evaluated using Mean Absolute Error (MAE), Root Mean
Squared Error (RMSE), and the R² score.

  Metric       Linear Regression   Random Forest
  ---------- ------------------- ---------------
  MAE                     0.4913          0.3254
  RMSE                    0.6726          0.4928
  R² Score                0.6652          0.8203

### Understanding the Results

-   **MAE:** The average absolute difference between actual and
    predicted values. Lower is better.
-   **RMSE:** The square root of the average squared prediction errors.
    It penalizes larger errors more strongly. Lower is better.
-   **R²:** Indicates the proportion of variation in the target that is
    explained by the model. Higher is better.

Random Forest performs better across all three metrics.

Since `MedHouseVal` is measured in units of \$100,000, the Random Forest
MAE of `0.3254` corresponds to an average absolute error of
approximately **\$32,540**.

The Random Forest R² score of `0.8203` means that the model explains
approximately 82.03% of the variation in the test-set target values.

These results are evaluation results on the test split used in this
notebook; performance may differ on other data.

## Final Model and Prediction Function

The Random Forest Regressor is selected as the final model based on its
evaluation results.

The trained model and the fitted scaler are saved using Joblib:

-   `house_price_model.pkl` --- the trained Random Forest model.
-   `house_price_scaler.pkl` --- the fitted `StandardScaler`.

Both files are needed when making predictions from new, unscaled feature
values. The scaler applies the same transformation used during model
training, and the model then predicts the target value.

The prediction function expects the eight features in this exact order:

1.  `MedInc`
2.  `HouseAge`
3.  `AveRooms`
4.  `AveBedrms`
5.  `Population`
6.  `AveOccup`
7.  `Latitude`
8.  `Longitude`

The model returns a value in units of \$100,000. The function multiplies
the prediction by 100,000 to return an estimated value in dollars.

Example of loading the saved files:

``` python
import joblib

rf_model = joblib.load("house_price_model.pkl")
scaler = joblib.load("house_price_scaler.pkl")
```

Use the prediction function included in the notebook with these loaded
objects. Supply feature values in their original units and in the
specified order.

## Repository Structure

A recommended GitHub repository layout is:

``` text
California-Housing-Price-Prediction/
│
├── California_Housing_Prediction.ipynb
├── california_housing.csv
├── house_price_model.pkl
├── house_price_scaler.pkl
├── README.md
└── requirements.txt
```

The dataset file should be included only if its source and license allow
redistribution. If it is not included, add instructions in the notebook
or repository describing how to obtain it.

## Installation

Create and activate a Python environment if desired, then install the
required libraries:

``` bash
pip install pandas numpy matplotlib seaborn scikit-learn joblib jupyter
```

Alternatively, install the packages listed in `requirements.txt` if one
is provided.

## How to Run

### Run the notebook from beginning to end

1.  Clone or download this repository.
2.  Make sure the dataset file is available at the path expected by the
    notebook.
3.  Install the required Python libraries.
4.  Open Jupyter Notebook or JupyterLab.
5.  Open `California_Housing_Prediction.ipynb`.
6.  Restart the kernel and run all cells from top to bottom.

Running the complete notebook performs preprocessing, trains the models,
evaluates them, saves the model and scaler files, and tests the
prediction function.

### Use the saved model without retraining

If the `.pkl` files are included, load both the model and scaler using
Joblib as shown in the [Final Model and Prediction
Function](#final-model-and-prediction-function) section. The prediction
code and the required feature order must also be followed.

For compatibility, use a Python and scikit-learn environment compatible
with the versions used to create the saved model. Pickle-based files
should only be loaded from trusted sources.

## Limitations

-   The dataset represents census block groups, not individual property
    listings. Predictions are estimates of block-group median house
    values, not valuations of specific homes.
-   The target variable is capped at approximately \$500,000, limiting
    the model's ability to distinguish higher values.
-   The model's performance depends on the available dataset features
    and may not generalize equally to other locations or time periods.
-   The current preprocessing workflow fits `StandardScaler` before the
    train-test split; this should be changed to fit on the training data
    only for a leakage-free evaluation.
-   The reported metrics describe the particular train-test split used
    in this project.

## Technologies

-   **Python** --- programming language
-   **Pandas** --- data manipulation and analysis
-   **NumPy** --- numerical operations
-   **Matplotlib** --- data visualization
-   **Seaborn** --- statistical visualization
-   **Scikit-learn** --- preprocessing, model training, and evaluation
-   **Joblib** --- saving and loading the trained model and scaler
-   **Jupyter Notebook** --- interactive development environment

------------------------------------------------------------------------

**Project:** California Housing Price Prediction\
**Task:** Regression\
**Selected Model:** Random Forest Regressor
