from typing import Any


import joblib
import numpy as np
import pandas as pd

from .preprocessing import PROJECT_ROOT, get_demographic_masks

MODELS_PATH = PROJECT_ROOT / "models"

MODEL_TYPES = {
    "log_reg": "log_reg",
    "gradient_boosting": "gb",
    "naive_bayes": "nb",
}

def load_models():
    return {
        "global": joblib.load(MODELS_PATH / "global_models.joblib"),
        "demographic": joblib.load(MODELS_PATH / "demographic_models.joblib"),
        "global_group": joblib.load(MODELS_PATH / "global_group_calibrated_models.joblib"),
    }

def prepare_input(patient_features, global_models):

    feature_names = list(global_models["scaler"].feature_names_in_)

    missing = set(feature_names) - set(patient_features.keys())
    extra = set(patient_features.keys()) - set(feature_names)

    if missing or extra:
        raise ValueError(
            f"Missing Features: {missing}; "
            f"Extra Features: {extra}"
        )

    X = pd.DataFrame(
        [patient_features],
        columns=feature_names
    )

    X = X.apply(pd.to_numeric, errors="raise")

    return X

def identify_group(X, category):
    masks = get_demographic_masks(X)

    for group, mask in masks[category].items():
        if mask.iloc[0]:
            return group

def all_method_pred(models, calibrated_models, X, model_type):
    prefix = MODEL_TYPES[model_type]

    # Logistic Regression uses the scaler fitted with its base model.
    features = models["scaler"].transform(X) if model_type == "log_reg" else X
    
    predictions = {
        "uncalibrated": float(models[model_type].predict_proba(features)[0,1])
    }

    for method in ("sigmoid", "isotonic"):
        model = calibrated_models[f"{prefix}_{method}"]
        predictions[method] = float(model.predict_proba(features)[0,1])

    return predictions

def predict_patient(patient_features, artifacts, model_type="log_reg", category="age"):
    if model_type not in MODEL_TYPES:
        raise ValueError(f"Invalid model type: {model_type}")
    
    global_models = artifacts["global"]["models"]
    X = prepare_input(patient_features, global_models)
    group = identify_group(X, category)

    return {
        "group": group,
        "predictions": {
            "Global": all_method_pred(global_models, artifacts["global"]["calibrated_models"], X, model_type),
            "Demographic": all_method_pred(artifacts["demographic"]["models"][category][group], artifacts["demographic"]["calibrated_models"][category][group], X, model_type),
            "Global Group": all_method_pred(global_models, artifacts["global_group"]["models"][category][group], X, model_type),
        }
    }