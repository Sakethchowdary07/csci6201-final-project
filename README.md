# California Housing Value Prediction

### CSCI 6201 – Final Project | Regression and Supervised Machine Learning

**Predicting California housing values through exploratory data analysis, machine learning, and regional affordability analysis.**

## Team Member

- Venkat Saketh Chowdary Maddineni

## Project Overview

Housing prices are influenced by several factors, including household income, property characteristics, and geographic location. Understanding how these factors relate to housing values can help uncover meaningful patterns and support data-driven analysis.

In this project, we use the California Housing Dataset from scikit-learn to explore the factors associated with median house values and evaluate how effectively different machine learning models can predict them.

We started with exploratory data analysis and a Linear Regression baseline, then expanded the project into a comparison of four regression algorithms. Beyond prediction accuracy, we also investigated feature importance, prediction errors, geographic patterns, regional affordability, and estimated mortgage payments.

The goal was not just to build a model, but to understand what the data tells us, where predictions perform well, and what limitations should be considered when interpreting the results.

**Important limitation:** The dataset is based on the 1990 California census. Its values are historical and should not be interpreted as current housing prices or present-day affordability estimates.

## Dataset

We use the California Housing Dataset provided by scikit-learn.

- **Observations:** 20,640
- **Input features:** 8
- **Target variable:** `MedHouseVal`
- **Source:** scikit-learn
- **Original data:** 1990 California census

### Input Features

| Feature | Description |
|---|---|
| `MedInc` | Median income in a block group |
| `HouseAge` | Median house age |
| `AveRooms` | Average number of rooms |
| `AveBedrms` | Average number of bedrooms |
| `Population` | Block-group population |
| `AveOccup` | Average household occupancy |
| `Latitude` | Geographic latitude |
| `Longitude` | Geographic longitude |

The target variable, `MedHouseVal`, represents median house value in units of $100,000.

**Dataset documentation:** https://scikit-learn.org/stable/datasets/real_world.html#california-housing-dataset

The dataset is loaded using `fetch_california_housing(as_frame=True)` from `sklearn.datasets`. It is downloaded automatically by scikit-learn when required and is not included in the GitHub repository.

## Research Questions

Our analysis focuses on the following questions:

1. **Relationship Analysis:** How is median household income associated with median house value, and what patterns can be identified through exploratory data analysis?
2. **Model Performance:** How accurately can different regression algorithms predict median house values, and which model performs best?
3. **Feature Importance:** Which housing and geographic features contribute most to the model's predictions?
4. **Prediction Error Analysis:** How do prediction errors vary across models and predicted house-value ranges?
5. **Regional Affordability:** How do housing affordability and estimated mortgage payments differ across broad regions of California?

## Project Methodology and Implementation

### 1. Exploratory Data Analysis

We began by examining the dataset's structure, feature distributions, descriptive statistics, and missing values.

The analysis included:

- Dataset dimensions, feature information, and descriptive statistics.
- Missing-value checks.
- Median income versus median house value.
- Distribution of median house values.
- Geographic patterns using latitude and longitude.
- Investigation of the upper-value limit in the target variable.

**Key observation:** Median household income showed a positive relationship with median house value. Areas with higher median incomes generally had higher housing values.

### 2. Target-Value Cap Analysis

One important characteristic of the dataset is its upper-value limit of 5.0, equivalent to $500,000 in the target's original scale.

We investigated this limitation and identified 27 observations at the maximum recorded value, representing approximately 0.13% of the dataset.

This matters because the model cannot learn the actual differences between properties whose recorded values have reached the dataset's upper limit.

### 3. Regression Models

We implemented and evaluated four regression algorithms using a consistent training and testing approach:

| Model | Configuration |
|---|---|
| Linear Regression | Baseline regression model |
| Decision Tree Regressor | Maximum depth: 8 |
| Random Forest Regressor | 100 estimators, maximum depth: 15 |
| Gradient Boosting Regressor | Gradient boosting model |

The comparison helped us understand how a simple linear approach performs against tree-based and ensemble learning methods.

### 4. Model Evaluation

We used three standard regression metrics:

- **Mean Absolute Error (MAE):** Measures the average absolute difference between actual and predicted values.
- **Mean Squared Error (MSE):** Penalizes larger prediction errors more heavily by squaring the differences.
- **R-squared (R²):** Measures how much of the variation in the target variable is explained by the model.

Since the target is expressed in units of $100,000, an MAE of 0.3332 corresponds to approximately $33,320 on the dataset's historical target scale.

### 5. Feature Importance Analysis

We examined Random Forest feature importance to understand which input variables contributed most to its predictions.

The most influential features were:

- Median Income (`MedInc`): 53.64%
- Average Occupancy (`AveOccup`): 13.87%
- Latitude: 8.79%
- Longitude: 8.72%

Median income was the strongest contributor to the model's predictions.

These importance scores describe the model's use of features; they do not establish causal relationships.

### 6. Prediction Error and Residual Analysis

We used actual-versus-predicted plots and residual visualizations to examine model behavior beyond the evaluation scores.

This helped us assess how closely predictions followed actual values, whether errors were distributed around zero, and how prediction patterns differed between models.

### 7. Geographic and Regional Affordability Analysis

We extended the analysis using geographic information from latitude and longitude to group observations into broad Southern, Central, and Northern California regions.

The regional comparisons were based on latitude-based groupings rather than official administrative boundaries.

We calculated regional median house values, median incomes, and price-to-income ratios to explore differences in historical housing affordability.

We also estimated mortgage payments using the following assumptions:

- 20% down payment.
- 6.5% annual interest rate.
- 30-year fixed mortgage.

The resulting estimates were compared with regional median monthly income to understand the potential mortgage-payment burden.

These calculations are illustrative and exclude property taxes, insurance, HOA fees, closing costs, and other expenses. They are not current mortgage quotes or present-day affordability estimates.

## Results and Model Comparison

The following table summarizes the test-set performance of all four models.

| Model | MAE | MSE | R² |
|---|---:|---:|---:|
| Linear Regression | 0.5332 | 0.5559 | 0.5758 |
| Decision Tree | 0.4482 | 0.4220 | 0.6779 |
| Random Forest | **0.3332** | **0.2616** | **0.8004** |
| Gradient Boosting | 0.3716 | 0.2940 | 0.7756 |

**Key finding:** Random Forest achieved the best overall performance, with the lowest MAE and MSE and the highest R² of 0.8004.

It explained approximately 80% of the variation in median house values on the test set, outperforming the other three models.

### Regional Affordability Results

| Region | Median House Value | Price-to-Income Ratio |
|---|---:|---:|
| Southern California | $190,700 | 5.23 |
| Central California | $161,900 | 4.73 |
| Northern California | $156,900 | 4.66 |

Southern California had the highest price-to-income ratio among the three groupings.

### Estimated Monthly Mortgage Payments

| Region | Estimated Monthly EMI | EMI-to-Income Ratio |
|---|---:|---:|
| Southern California | $964.28 | 31.74% |
| Central California | $818.65 | 28.73% |
| Northern California | $793.37 | 28.28% |

Under the stated mortgage assumptions, Southern California had the highest estimated monthly payment and mortgage-payment-to-income ratio.

## Key Takeaways

- Median household income showed a positive relationship with median house value.
- Random Forest outperformed Linear Regression, Decision Tree, and Gradient Boosting.
- Median income was the most influential feature in the Random Forest model.
- Residual and actual-versus-predicted visualizations provided additional insight into prediction behavior.
- Geographic analysis revealed differences in historical housing values across broad California regions.
- The target-value cap is an important limitation when interpreting predictions at the upper end of the housing-value range.
- Regional affordability and mortgage calculations extended the project beyond model evaluation into practical data analysis.

## Limitations and Future Improvements

Although the models produced useful results, several limitations should be considered:

- The dataset is based on 1990 census information and does not reflect today's housing market.
- The target variable has an upper-value cap, which limits the model's ability to distinguish higher-valued properties.
- Regional groupings are approximate and based on latitude rather than official geographic boundaries.
- Feature importance indicates predictive contribution, not causation.
- Mortgage estimates rely on simplified assumptions and exclude several real-world ownership costs.

Future improvements could include testing additional feature-engineering techniques, applying cross-validation and systematic hyperparameter tuning, evaluating models on more recent housing data, and investigating more detailed geographic groupings.

## Testing and Reproducibility

We added automated tests to verify important parts of the project and help ensure that the analysis behaves as expected.

**Test results: 7 tests passed.**

The project maintains its Python analysis code, generated outputs, and supporting documentation in GitHub.

## Project Structure

```text
California-Housing-Value-Prediction/
│
├── analysis.py
├── requirements.txt
├── README.md
├── outputs/
│   ├── Visualizations
│   ├── Model Results
│   └── Analysis Outputs
│
└── tests/
    └── Automated Tests
```

The `outputs/` directory contains the generated visualizations, descriptive statistics, and model evaluation results. The `tests/` directory contains automated project tests.

## How to Run the Project

### 1. Clone the repository

```bash
git clone https://github.com/Sakethchowdary07/csci6201-final-project.git
```

### 2. Navigate to the project directory

```bash
cd csci6201-final-project
```

### 3. Install dependencies

```bash
python -m pip install -r requirements.txt
```

### 4. Run the analysis

```bash
python analysis.py
```

The first run requires an internet connection so scikit-learn can download the California Housing Dataset.

The script generates the analysis outputs and saves the results in the `outputs/` directory.

### 5. Run automated tests

```bash
python -m pytest
```

## Repository

**GitHub:** https://github.com/Sakethchowdary07/csci6201-final-project

---

## Acknowledgment

This project was completed as part of CSCI 6201. It gave us the opportunity to apply concepts from data analysis, regression, machine learning, model evaluation, and data visualization to a real-world dataset.

More importantly, it helped us understand that building a predictive model is only one part of the process. Interpreting results, investigating errors, understanding data limitations, and communicating findings are equally important when working with machine learning.
