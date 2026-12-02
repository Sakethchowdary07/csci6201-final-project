"""
CSCI 6201 Lab 2 — California Housing Dataset
Run: python analysis.py

The first run downloads the California Housing dataset through scikit-learn.
Generated charts and metrics are saved in the outputs/ folder.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from sklearn.datasets import fetch_california_housing
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

OUTPUT_DIR = Path("outputs")
OUTPUT_DIR.mkdir(exist_ok=True)


def main():
    # 1. Load the dataset
    housing = fetch_california_housing(as_frame=True)
    X = housing.data
    y = housing.target  # Target is in units of $100,000.

    df = X.copy()
    df["MedHouseVal"] = y

    print("\n=== DATASET OVERVIEW ===")
    print(f"Number of samples: {X.shape[0]}")
    print(f"Number of input features: {X.shape[1]}")
    print("\nFeature names:")
    for name in X.columns:
        print(f" - {name}")
    print("\nTarget: MedHouseVal (median house value, in units of $100,000)")
    print("\nFirst five rows:")
    print(df.head())

    # 2. Exploratory data analysis
    print("\n=== DATA SHAPE ===")
    print(df.shape)

    print("\n=== DESCRIPTIVE STATISTICS ===")
    print(df.describe().round(3))

    # 2A. Investigate the upper cap in the target variable
    cap_value = 5.0
    capped_records = df[df["MedHouseVal"] == cap_value]
    capped_count = len(capped_records)
    capped_percentage = (capped_count / len(df)) * 100

    print("\n=== TARGET CAP INVESTIGATION ===")
    print(f"Maximum target value: {cap_value:.1f} ($500,000)")
    print(f"Number of capped records: {capped_count}")
    print(f"Percentage of capped records: {capped_percentage:.2f}%")
    print(
        f"Number of uncapped records: {len(df) - capped_count}"
    )
    cap_summary = pd.DataFrame(
        {
            "Metric": [
                "Total records",
                "Capped records",
                "Uncapped records",
                "Capped percentage",
            ],
            "Value": [
                len(df),
                capped_count,
                len(df) - capped_count,
                capped_percentage,
            ],
        }
    )
    cap_summary.to_csv(
        OUTPUT_DIR / "target_cap_summary.csv",
        index=False,
    )

    print("\n=== MINIMUM VALUES ===")
    print(df.min().round(3))

    print("\n=== MAXIMUM VALUES ===")
    print(df.max().round(3))

    print("\n=== MISSING VALUES BY COLUMN ===")
    print(df.isnull().sum())

    # Save a compact summary for the project repository.
    df.describe().round(3).to_csv(OUTPUT_DIR / "descriptive_statistics.csv")
    df.isnull().sum().rename("missing_values").to_csv(
        OUTPUT_DIR / "missing_values.csv"
    )

    # 3. Visualization 1: median income vs median house value
    plt.figure(figsize=(8, 5))
    plt.scatter(
        df["MedInc"],
        df["MedHouseVal"],
        alpha=0.35,
        s=12,
    )
    plt.title("Median Income vs. Median House Value")
    plt.xlabel("Median income (dataset units)")
    plt.ylabel("Median house value (units of $100,000)")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "income_vs_house_value.png", dpi=200)
    plt.close()

    # 4. Visualization 2: distribution of the target
    plt.figure(figsize=(8, 5))
    plt.hist(df["MedHouseVal"], bins=35, edgecolor="black")
    plt.title("Distribution of Median House Values")
    plt.xlabel("Median house value (units of $100,000)")
    plt.ylabel("Number of districts")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "house_value_distribution.png", dpi=200)
    plt.close()

    # 5. Visualization: target cap investigation
    plt.figure(figsize=(8, 5))

    plt.hist(
        df["MedHouseVal"],
        bins=35,
        edgecolor="black",
    )

    plt.axvline(
        x=cap_value,
        linestyle="--",
        linewidth=2,
        label="Upper cap: $500,000",
    )

    plt.title("California Housing Target Distribution and Upper Cap")
    plt.xlabel("Median house value (units of $100,000)")
    plt.ylabel("Number of districts")
    plt.legend()
    plt.tight_layout()

    plt.savefig(
        OUTPUT_DIR / "target_cap_distribution.png",
        dpi=300,
    )
    plt.close()

    # 5. Visualization 3: geographic distribution of house values
    plt.figure(figsize=(10, 7))

    scatter = plt.scatter(
        df["Longitude"],
        df["Latitude"],
        c=df["MedHouseVal"],
        cmap="viridis",
        alpha=0.6,
        s=10,
    )

    plt.colorbar(scatter, label="Median house value ($100,000 units)")
    plt.title("Geographic Distribution of California House Values")
    plt.xlabel("Longitude")
    plt.ylabel("Latitude")
    plt.grid(alpha=0.15)
    plt.tight_layout()

    plt.savefig(OUTPUT_DIR / "geographic_house_values.png", dpi=300)
    plt.close()

    # 6. Regional income and housing affordability analysis
    df["Region"] = pd.cut(
        df["Latitude"],
        bins=[-float("inf"), 35, 37.5, float("inf")],
        labels=["Southern California", "Central California", "Northern California"],
    )

    regional_stats = (
        df.groupby("Region", observed=True)
        .agg(
            Districts=("MedHouseVal", "count"),
            MedianIncome=("MedInc", "median"),
            MedianHouseValue=("MedHouseVal", "median"),
        )
        .reset_index()
    )

    # Convert dataset units into approximate dollar values.
    regional_stats["MedianIncome_USD"] = (
        regional_stats["MedianIncome"] * 10000
    )
    regional_stats["MedianHouseValue_USD"] = (
        regional_stats["MedianHouseValue"] * 100000
    )

    # House value-to-income ratio.
    regional_stats["PriceToIncomeRatio"] = (
        regional_stats["MedianHouseValue"] * 10
        / regional_stats["MedianIncome"]
    )

    # Save regional analysis.
    regional_stats.to_csv(
        OUTPUT_DIR / "regional_affordability.csv",
        index=False,
    )

    print("\n=== REGIONAL AFFORDABILITY ANALYSIS ===")
    print(
        regional_stats[
            [
                "Region",
                "Districts",
                "MedianIncome_USD",
                "MedianHouseValue_USD",
                "PriceToIncomeRatio",
            ]
        ].round(2).to_string(index=False)
    )

    # Plot regional house value-to-income ratios.
    plt.figure(figsize=(9, 6))

    plt.bar(
        regional_stats["Region"].astype(str),
        regional_stats["PriceToIncomeRatio"],
    )

    plt.title("Housing Value-to-Income Ratio by California Region")
    plt.xlabel("Region")
    plt.ylabel("Median House Value / Median Household Income")
    plt.xticks(rotation=15)
    plt.tight_layout()

    plt.savefig(
        OUTPUT_DIR / "regional_affordability.png",
        dpi=300,
    )
    plt.close()

    # 7. Regional mortgage / EMI affordability analysis

    # Mortgage assumptions (illustrative).
    down_payment_rate = 0.20
    annual_interest_rate = 0.065
    loan_term_years = 30

    monthly_interest_rate = annual_interest_rate / 12
    number_of_payments = loan_term_years * 12

    # Calculate down payment and loan amount.
    regional_stats["DownPayment_USD"] = (
        regional_stats["MedianHouseValue_USD"] * down_payment_rate
    )

    regional_stats["LoanAmount_USD"] = (
        regional_stats["MedianHouseValue_USD"]
        - regional_stats["DownPayment_USD"]
    )

    # Calculate fixed monthly mortgage payment (EMI).
    regional_stats["MonthlyEMI_USD"] = (
        regional_stats["LoanAmount_USD"]
        * monthly_interest_rate
        * (1 + monthly_interest_rate) ** number_of_payments
        / (
            (1 + monthly_interest_rate) ** number_of_payments - 1
        )
    )

    # Estimate monthly income from annual median income.
    regional_stats["MonthlyIncome_USD"] = (
        regional_stats["MedianIncome_USD"] / 12
    )

    # Calculate EMI as a percentage of monthly income.
    regional_stats["EMIToIncome_Percent"] = (
        regional_stats["MonthlyEMI_USD"]
        / regional_stats["MonthlyIncome_USD"]
        * 100
    )

    # Save regional mortgage affordability results.
    regional_stats[
        [
            "Region",
            "MedianHouseValue_USD",
            "DownPayment_USD",
            "LoanAmount_USD",
            "MonthlyIncome_USD",
            "MonthlyEMI_USD",
            "EMIToIncome_Percent",
        ]
    ].to_csv(
        OUTPUT_DIR / "regional_mortgage_affordability.csv",
        index=False,
    )

    print("\n=== REGIONAL MORTGAGE AFFORDABILITY ===")
    print(
        regional_stats[
            [
                "Region",
                "DownPayment_USD",
                "MonthlyEMI_USD",
                "MonthlyIncome_USD",
                "EMIToIncome_Percent",
            ]
        ].round(2).to_string(index=False)
    )

    # Visualize monthly mortgage payments by region.
    plt.figure(figsize=(9, 6))

    plt.bar(
        regional_stats["Region"].astype(str),
        regional_stats["MonthlyEMI_USD"],
    )

    plt.title("Estimated Monthly Mortgage Payment by California Region")
    plt.xlabel("Region")
    plt.ylabel("Monthly Mortgage Payment (USD)")
    plt.xticks(rotation=15)
    plt.tight_layout()

    plt.savefig(
        OUTPUT_DIR / "regional_monthly_emi.png",
        dpi=300,
    )
    plt.close()

    print("\n=== VISUALIZATION NOTES ===")
    print(
        "1. Income vs. value: inspect whether higher median income generally "
        "corresponds to higher median house value. The relationship may not "
        "be perfectly linear, and the target has an upper cap in this dataset."
    )
    print(
        "2. Target histogram: inspect the spread and skew of median house values. "
        "Look for a concentration of observations near the upper end."
    )
    print(
        "3. Geographic distribution: inspect how house values vary across "
        "California using latitude and longitude. Higher-value areas appear "
        "in brighter colors."
    )

    # 5. Train/test split and baseline models
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42
    )

    models = {
        "Linear Regression": LinearRegression(),
        "Decision Tree": DecisionTreeRegressor(max_depth=8, random_state=42),
        "Random Forest": RandomForestRegressor(
            n_estimators=100,
            max_depth=15,
            random_state=42,
            n_jobs=1,
        ),
        "Gradient Boosting": GradientBoostingRegressor(
            n_estimators=100,
            learning_rate=0.1,
            max_depth=3,
            random_state=42,
        ),
    }

    results = []
    model_predictions = {}
    for model_name, model in models.items():
        model.fit(X_train, y_train)
        if model_name == "Random Forest":
            feature_importance = pd.DataFrame(
                {
                    "Feature": X.columns,
                    "Importance": model.feature_importances_,
                }
            )

            feature_importance = feature_importance.sort_values(
                by="Importance",
                ascending=False,
            )

            feature_importance.to_csv(
                OUTPUT_DIR / "feature_importance.csv",
                index=False,
            )

            print("\n=== RANDOM FOREST FEATURE IMPORTANCE ===")
            print(feature_importance.round(4).to_string(index=False))
        predictions = model.predict(X_test)
        model_predictions[model_name] = predictions

        mae = mean_absolute_error(y_test, predictions)
        mse = mean_squared_error(y_test, predictions)
        r2 = r2_score(y_test, predictions)

        results.append(
            {
                "Model": model_name,
                "MAE (target units)": mae,
                "MSE (target units squared)": mse,
                "R2": r2,
            }
        )

        print(f"\n=== {model_name} ===")
        print(f"MAE: {mae:.4f} target units")
        print(f"MSE: {mse:.4f} target units squared")
        print(f"R-squared: {r2:.4f}")

    results_df = pd.DataFrame(results)
    results_df.to_csv(OUTPUT_DIR / "model_results.csv", index=False)

    print("\n=== MODEL COMPARISON ===")
    print(results_df.round(4).to_string(index=False))
    # Actual vs. Predicted visualization for all models
    fig, axes = plt.subplots(2, 2, figsize=(14, 11))
    axes = axes.flatten()

    for ax, (model_name, predictions) in zip(axes, model_predictions.items()):
        ax.scatter(y_test, predictions, alpha=0.3, s=10)

        # Reference line for perfect predictions
        min_value = min(y_test.min(), predictions.min())
        max_value = max(y_test.max(), predictions.max())

        ax.plot(
            [min_value, max_value],
            [min_value, max_value],
            linestyle="--",
            linewidth=2,
        )

        ax.set_title(f"{model_name}: Actual vs. Predicted")
        ax.set_xlabel("Actual House Value ($100,000 units)")
        ax.set_ylabel("Predicted House Value ($100,000 units)")
        ax.grid(alpha=0.2)

    plt.tight_layout()
    plt.savefig(
        OUTPUT_DIR / "actual_vs_predicted.png",
        dpi=300,
    )
    plt.close()
    # Residual analysis for all models
    fig, axes = plt.subplots(2, 2, figsize=(14, 11))
    axes = axes.flatten()

    for ax, (model_name, predictions) in zip(axes, model_predictions.items()):
        residuals = y_test - predictions

        ax.scatter(predictions, residuals, alpha=0.3, s=10)
        ax.axhline(y=0, linestyle="--", linewidth=2)

        ax.set_title(f"{model_name}: Residual Analysis")
        ax.set_xlabel("Predicted House Value ($100,000 units)")
        ax.set_ylabel("Residual ($100,000 units)")
        ax.grid(alpha=0.2)

    plt.tight_layout()
    plt.savefig(
        OUTPUT_DIR / "residual_analysis.png",
        dpi=300,
    )
    plt.close()

    
    # Model comparison visualizations
    # 1. MAE comparison
    plt.figure(figsize=(9, 6))
    plt.bar(results_df["Model"], results_df["MAE (target units)"])
    plt.title("Model Comparison - Mean Absolute Error")
    plt.xlabel("Machine Learning Model")
    plt.ylabel("MAE (target units)")
    plt.xticks(rotation=15)
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "model_mae_comparison.png", dpi=300)
    plt.close()

    # 2. MSE comparison
    plt.figure(figsize=(9, 6))
    plt.bar(results_df["Model"], results_df["MSE (target units squared)"])
    plt.title("Model Comparison - Mean Squared Error")
    plt.xlabel("Machine Learning Model")
    plt.ylabel("MSE (target units squared)")
    plt.xticks(rotation=15)
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "model_mse_comparison.png", dpi=300)
    plt.close()

    # 3. R-squared comparison
    plt.figure(figsize=(9, 6))
    plt.bar(results_df["Model"], results_df["R2"])
    plt.title("Model Comparison - R-squared")
    plt.xlabel("Machine Learning Model")
    plt.ylabel("R-squared")
    plt.ylim(0, 1)
    plt.xticks(rotation=15)
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "model_r2_comparison.png", dpi=300)
    plt.close()

    print(f"\nSaved charts and output files in: {OUTPUT_DIR.resolve()}")
    print(
        "\nReminder: the target is measured in units of $100,000 and the data "
        "comes from the 1990 census. Do not interpret it as current market prices."
    )


if __name__ == "__main__":
    main()
