import pandas as pd
import joblib   # for saving and loading models for web demo


from .preprocessing import (
    PROJECT_ROOT,
    PROCESSED_DATA_PATH,
    TARGET,
    get_demographic_masks
)

from .training import (
    load_all_datasets,
    train_models,
    train_demographic_models,
    predict_uncalibrated
)

from .calibration import (
    calibrate_models,
    calibrate_demographic_models,
    calibrate_global_by_demographic,
    predict_calibrated
)

PREDICTIONS_PATH = PROCESSED_DATA_PATH / "predictions"
MODELS_PATH = PROJECT_ROOT / "models"

PREDICTION_COLUMNS = [
    "y_true",
    "log_reg_uncalibrated",
    "log_reg_sigmoid",
    "log_reg_isotonic",
    "gb_uncalibrated",
    "gb_sigmoid",
    "gb_isotonic",
    "nb_uncalibrated",
    "nb_sigmoid",
    "nb_isotonic",
]

def save_models(
    global_models,
    demographic_models,
    global_calibrated_models,
    demographic_calibrated_models,
    global_group_calibrated_models
):
    MODELS_PATH.mkdir(parents=True, exist_ok=True)

    # Save global models and their calibrated versions
    joblib.dump(
        {
            "models": global_models,
            "calibrated_models": global_calibrated_models
        },
        MODELS_PATH / "global_models.joblib",
        compress=3
    )

    # Save demographic models and their calibrated versions
    joblib.dump(
        {
            "models": demographic_models,
            "calibrated_models": demographic_calibrated_models
        },
        MODELS_PATH / "demographic_models.joblib",
        compress=3
    )

    # Save global with demographic calibration models
    joblib.dump(
        {
            "models": global_group_calibrated_models
        },
        MODELS_PATH / "global_group_calibrated_models.joblib",
        compress=3
    )

    print(f"Models saved to {MODELS_PATH}")
    




def create_prediction_dataframe(
    models,
    calibrated_models,
    test_df
):
    uncalibrated = predict_uncalibrated(models, test_df)

    calibrated = predict_calibrated(
        models,
        calibrated_models,
        test_df
    )

    results = pd.DataFrame({
        "y_true": test_df[TARGET].to_numpy(),
        **uncalibrated,
        **calibrated
    })

    return results[PREDICTION_COLUMNS]

def save_predictions(
    global_data,
    demographic_data,
    global_models,
    demographic_models,
    global_calibrated_models,
    demographic_calibrated_models,
    global_group_calibrated_models
):
    PREDICTIONS_PATH.mkdir(parents=True, exist_ok=True)

    global_test = global_data["test"]

    global_predictions = create_prediction_dataframe(
        global_models,
        global_calibrated_models,
        global_test
    )

    for category, groups in get_demographic_masks(global_test).items():
        for group, mask in groups.items():

            test_df = demographic_data[category][group]["test"]

            # Verify that the test observations match
            expected = global_test.loc[mask].reset_index(drop=True)

            if not expected.equals(test_df.reset_index(drop=True)):
                raise ValueError(
                    f"Test data mismatch for {category}: {group}"
                )

            # Approach 1: Global
            baseline = global_predictions.loc[
                mask.to_numpy()
            ].reset_index(drop=True)

            baseline.to_csv(
                PREDICTIONS_PATH /
                f"global_{category}_{group}_predictions.csv",
                index=False
            )

            # Approach 2: Demographic
            results = create_prediction_dataframe(
                demographic_models[category][group],
                demographic_calibrated_models[category][group],
                test_df
            )

            results.to_csv(
                PREDICTIONS_PATH /
                f"{category}_{group}_predictions.csv",
                index=False
            )

            # Approach 3: Global with demographic calibration
            results = create_prediction_dataframe(
                global_models,
                global_group_calibrated_models[category][group],
                test_df
            )

            results.to_csv(
                PREDICTIONS_PATH /
                f"{category}_{group}_global_calibrated_predictions.csv",
                index=False
            )

            print(f"Saved predictions for {category}: {group}")

def main():
    
    # Load processed datasets
    global_data, demographic_data = load_all_datasets()

    # Train models
    global_models = train_models(global_data["train"])

    demographic_models = train_demographic_models(
        demographic_data
    )

    # Approach 1: Global calibration
    global_calibrated_models = calibrate_models(
        global_models,
        global_data["cal"]
    )

    # Approach 2: Demographic calibration
    demographic_calibrated_models = calibrate_demographic_models(
        demographic_models,
        demographic_data
    )

    # Approach 3: Global with demographic calibration
    global_group_calibrated_models = calibrate_global_by_demographic(
        global_models,
        demographic_data
    )

    # Save all models
    save_models(
        global_models,
        demographic_models,
        global_calibrated_models,
        demographic_calibrated_models,
        global_group_calibrated_models
    )

    # Save all test predictions
    save_predictions(
        global_data,
        demographic_data,
        global_models,
        demographic_models,
        global_calibrated_models,
        demographic_calibrated_models,
        global_group_calibrated_models
    )


if __name__ == "__main__":
    main()