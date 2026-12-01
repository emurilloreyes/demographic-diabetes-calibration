from pathlib import Path

import pandas as pd
from sklearn.metrics import brier_score_loss, roc_auc_score, average_precision_score

from .preprocessing import PROCESSED_DATA_PATH

PREDICTIONS_PATH = PROCESSED_DATA_PATH / "predictions"
EVALUATION_PATH = PREDICTIONS_PATH / "evaluation"

DEMOGRAPHIC_GROUPS = {
    "sex": ["female", "male"],
    "age": ["younger_adult", "middle_age", "older"],
    "income": ["lower_income", "middle_income", "higher_income"],
    "education": ["below_high_school", "high_school", "some_college_or_higher"],
}

APPROACH_FILES = {
    "Global": "global_{category}_{group}_predictions.csv",
    "Demographic": "{category}_{group}_predictions.csv",
    "Global w/ Demographic Calibration": "{category}_{group}_global_calibrated_predictions.csv",
}

EVALUATION_FILES = {
    "Global": "global_evaluation.csv",
    "Demographic": "demographic_evaluation.csv",
    "Global w/ Demographic Calibration": "global_group_evaluation.csv",
}

METRICS = ["Brier Score", "ROC-AUC", "PR-AUC"]

CALIBRATION_METHODS = ["uncalibrated", "sigmoid", "isotonic"]

ALGORITHMS = {
    "log_reg": "Logistic Regression",
    "gb": "Gradient Boosting",
    "nb": "Naive Bayes",
}

MODEL_COLUMNS = [f"{prefix}_{method}" for prefix in ALGORITHMS for method in CALIBRATION_METHODS]


def load_predictions(predictions_path=PREDICTIONS_PATH):

    predictions_path = Path(predictions_path)
    return {
        approach: {
            category: {
                group: pd.read_csv(predictions_path / pattern.format(category=category, group=group))
                for group in groups
            }
            for category, groups in DEMOGRAPHIC_GROUPS.items()
        }
        for approach, pattern in APPROACH_FILES.items()
    }

def evaluate_predictions(predictions):

    rows = []
    for category, groups in predictions.items():
        for group, df in groups.items():
            y_true = df["y_true"]
            if y_true.nunique() != 2:
                raise ValueError(f"Both classes are required to evaluate {category}/{group}.")
            for name in MODEL_COLUMNS:
                y_pred = df[name]
                rows.append({
                    "Category": category,
                    "Group": group,
                    "Model": name,
                    "Brier Score": brier_score_loss(y_true, y_pred),
                    "ROC-AUC": roc_auc_score(y_true, y_pred),
                    "PR-AUC": average_precision_score(y_true, y_pred),
                })
    return pd.DataFrame(rows)

def evaluate_all_approaches(predictions):
    return {approach: evaluate_predictions(groups) for approach, groups in predictions.items()}

def save_evaluation_results(results, predictions_path=PREDICTIONS_PATH):
    evaluation_path = Path(predictions_path) / "evaluation"
    evaluation_path.mkdir(parents=True, exist_ok=True)

    for approach, df in results.items():
        df.to_csv(
            evaluation_path / EVALUATION_FILES[approach],
            index=False
        )

def combine_results(results):
    comparison = pd.concat([
        df.assign(Approach=approach) for approach, df in results.items()
    ], ignore_index=True)
    comparison["Algorithm"] = comparison["Model"].apply(
        lambda name: ALGORITHMS[name.rsplit("_", 1)[0]]
    )
    comparison["Calibration"] = comparison["Model"].str.rsplit("_", n=1).str[-1]
    return comparison

def compare_calibration(comparison):
    result = comparison.pivot(
        index=["Category", "Group", "Approach", "Algorithm"],
        columns="Calibration", values="Brier Score"
    ).reset_index()
    result["Sigmoid Improvement"] = result["uncalibrated"] - result["sigmoid"]
    result["Isotonic Improvement"] = result["uncalibrated"] - result["isotonic"]
    return result

def compare_approaches(comparison):
    result = comparison.pivot(
        index=["Category", "Group", "Algorithm", "Calibration"],
        columns="Approach",
        values="Brier Score"
    ).reset_index()

    # Absolute Brier Score improvements
    result["Demographic Improvement"] = (
        result["Global"] - result["Demographic"]
    )

    result["Demographic Calibration Improvement"] = (
        result["Global"] - result["Global w/ Demographic Calibration"]
    )

    # Prevent division by zero
    baseline = result["Global"].where(result["Global"] > 0)

    # Relative improvements (Brier Skill Score)
    result["Demographic BSS"] = (
        result["Demographic Improvement"] / baseline
    )

    result["Demographic Calibration BSS"] = (
        result["Demographic Calibration Improvement"] / baseline
    )

    return result

def summarize_approach_improvements(approach_comparison):
    return approach_comparison.groupby(
        ["Algorithm", "Calibration"]
    )[[
        "Demographic Improvement",
        "Demographic Calibration Improvement",
        "Demographic BSS",
        "Demographic Calibration BSS"
    ]].mean()

def average_performance(comparison):
    return comparison.groupby(["Algorithm", "Approach", "Calibration"])[METRICS].mean().reset_index()

def category_performance(comparison):
    return comparison.groupby(["Category", "Algorithm", "Approach", "Calibration"])[METRICS].mean().reset_index()

def main():
    predictions = load_predictions()
    results = evaluate_all_approaches(predictions)

    save_evaluation_results(results)

    comparison = combine_results(results)

    # Average model performance
    print("Average performance across demographic groups:")
    print(average_performance(comparison).to_string(index=False))

    # Individual subgroup improvements
    approach_comparison = compare_approaches(comparison)

    print("\nIndividual subgroup improvements over the global baseline:")
    print(approach_comparison.to_string(index=False))

    approach_comparison.to_csv(
        EVALUATION_PATH / "subgroup_improvements.csv",
        index=False
    )

    # Average improvements across all subgroups
    approach_summary = summarize_approach_improvements(
        approach_comparison
    )

    print("\nAverage improvements over the global baseline:")
    print(approach_summary.to_string())

    approach_summary.to_csv(
        EVALUATION_PATH / "average_improvements.csv"
    )

if __name__ == "__main__":
    main()