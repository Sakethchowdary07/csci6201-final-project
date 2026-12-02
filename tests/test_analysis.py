import subprocess
import sys
from pathlib import Path
import pandas as pd

OUTPUT_DIR = Path("outputs")

def test_all_expected_output_files_exist():
    expected_files = [
        "actual_vs_predicted.png",
        "descriptive_statistics.csv",
        "feature_importance.csv",
        "geographic_house_values.png",
        "house_value_distribution.png",
        "income_vs_house_value.png",
        "missing_values.csv",
        "model_mae_comparison.png",
        "model_mse_comparison.png",
        "model_r2_comparison.png",
        "model_results.csv",
        "regional_affordability.csv",
        "regional_affordability.png",
        "regional_mortgage_affordability.csv",
        "regional_monthly_emi.png",
        "residual_analysis.png",
        "target_cap_distribution.png",
        "target_cap_summary.csv",
    ]

    for filename in expected_files:
        file_path = OUTPUT_DIR / filename
        assert file_path.exists(), f"Missing output file: {filename}"
        assert file_path.stat().st_size > 0, f"Empty output file: {filename}"

def test_model_results_are_valid():
    results = pd.read_csv(OUTPUT_DIR / "model_results.csv")

    expected_models = {
        "Linear Regression",
        "Decision Tree",
        "Random Forest",
        "Gradient Boosting",
    }

    assert set(results["Model"]) == expected_models
    assert results["MAE (target units)"].notna().all()
    assert results["MSE (target units squared)"].notna().all()
    assert results["R2"].notna().all()
    assert (results["MAE (target units)"] >= 0).all()
    assert (results["MSE (target units squared)"] >= 0).all()
    assert results["R2"].between(-1, 1).all()
    best_model = results.loc[
        results["MAE (target units)"].idxmin(), "Model"
    ]
    assert best_model == "Random Forest"

def test_feature_importance_is_valid():
    importance = pd.read_csv(OUTPUT_DIR / "feature_importance.csv")
    assert len(importance) == 8
    assert importance["Feature"].nunique() == 8
    assert importance["Importance"].notna().all()
    assert (importance["Importance"] >= 0).all()
    assert abs(importance["Importance"].sum() - 1.0) < 0.001
    top_feature = importance.iloc[0]["Feature"]
    assert top_feature == "MedInc"

def test_target_cap_summary_is_valid():
    summary = pd.read_csv(OUTPUT_DIR / "target_cap_summary.csv")
    values = dict(zip(summary["Metric"], summary["Value"]))
    assert values["Total records"] == 20640
    assert values["Capped records"] == 27
    assert values["Uncapped records"] == 20613
    assert abs(values["Capped percentage"] - 0.130814) < 0.001

def test_regional_mortgage_affordability_is_valid():
    mortgage = pd.read_csv(
        OUTPUT_DIR / "regional_mortgage_affordability.csv"
    )

    expected_regions = {
        "Southern California",
        "Central California",
        "Northern California",
    }

    assert set(mortgage["Region"]) == expected_regions

    numeric_columns = [
        "MedianHouseValue_USD",
        "DownPayment_USD",
        "LoanAmount_USD",
        "MonthlyIncome_USD",
        "MonthlyEMI_USD",
        "EMIToIncome_Percent",
    ]

    assert mortgage[numeric_columns].notna().all().all()
    assert (mortgage["DownPayment_USD"] > 0).all()
    assert (mortgage["LoanAmount_USD"] > 0).all()
    assert (mortgage["MonthlyEMI_USD"] > 0).all()
    assert (mortgage["EMIToIncome_Percent"] > 0).all()

    # Verify the 20% down-payment assumption.
    expected_down_payment = (
        mortgage["MedianHouseValue_USD"] * 0.20
    )

    assert (
        mortgage["DownPayment_USD"] - expected_down_payment
    ).abs().max() < 0.01

    # Verify the loan amount equals the remaining 80%.
    expected_loan = (
        mortgage["MedianHouseValue_USD"] * 0.80
    )

    assert (
        mortgage["LoanAmount_USD"] - expected_loan
    ).abs().max() < 0.01

    # Verify EMI-to-income percentages.
    expected_ratio = (
        mortgage["MonthlyEMI_USD"]
        / mortgage["MonthlyIncome_USD"]
        * 100
    )

    assert (
        mortgage["EMIToIncome_Percent"] - expected_ratio
    ).abs().max() < 0.01


def test_dataset_has_no_missing_values():
    missing = pd.read_csv(OUTPUT_DIR / "missing_values.csv")
    assert "missing_values" in missing.columns
    assert (missing["missing_values"] == 0).all()

def test_analysis_script_runs_successfully():
    project_dir = Path(__file__).resolve().parents[1]

    result = subprocess.run(
        [sys.executable, "analysis.py"],
        cwd=project_dir,
        capture_output=True,
        text=True,
        timeout=300,
    )

    assert result.returncode == 0, (
        f"analysis.py failed.\n"
        f"STDOUT:\n{result.stdout}\n"
        f"STDERR:\n{result.stderr}"
    )

    expected_file = project_dir / "outputs" / "model_results.csv"
    assert expected_file.exists()
    assert expected_file.stat().st_size > 0