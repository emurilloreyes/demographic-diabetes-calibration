from sklearn.calibration import CalibratedClassifierCV
from sklearn.frozen import FrozenEstimator
from .training import prepare_features

def calibrate_models(models, cal_df):
    X_scaled, X, y_cal = prepare_features(models, cal_df)

    calibrated_models = {}

    for name, model, features in [
        ("log_reg", models["log_reg"], X_scaled),
        ("gb", models["gradient_boosting"], X),
        ("nb", models["naive_bayes"], X),
    ]:
        for method in ("sigmoid", "isotonic"):

            calibrated_model = CalibratedClassifierCV(
                FrozenEstimator(model),
                method=method
            )

            calibrated_model.fit(features, y_cal)

            calibrated_models[f"{name}_{method}"] = (
                calibrated_model
            )

    return calibrated_models

def calibrate_demographic_models(
    demographic_models,
    demographic_data
):
    calibrated_models = {}

    for category, groups in demographic_data.items():
        calibrated_models[category] = {}

        for group, datasets in groups.items():

            calibrated_models[category][group] = calibrate_models(
                demographic_models[category][group],
                datasets["cal"]
            )

            print(f"Calibrated models for {category}: {group}")

    return calibrated_models

def calibrate_global_by_demographic(
    global_models,
    demographic_data
):
    calibrated_models = {}

    for category, groups in demographic_data.items():
        calibrated_models[category] = {}

        for group, datasets in groups.items():

            calibrated_models[category][group] = calibrate_models(
                global_models,
                datasets["cal"]
            )

            print(f"Calibrated global models for {category}: {group}")

    return calibrated_models


def predict_calibrated(models, calibrated_models, df):
    X_scaled, X, _ = prepare_features(models, df)

    predictions = {}

    for name, model in calibrated_models.items():

        if name.startswith("log_reg"):
            features = X_scaled
        else:
            features = X

        predictions[name] = model.predict_proba(features)[:, 1]

    return predictions