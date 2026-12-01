import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.naive_bayes import GaussianNB

from .preprocessing import (
    PROCESSED_DATA_PATH,
    get_demographic_masks,
    separate_features_target
)

def load_processed_data(category, group):

    return {
        split: pd.read_csv(
            PROCESSED_DATA_PATH / category / f"{group}_{split}.csv"
        )
        for split in ("train", "cal", "test")
    }

def load_all_datasets():

    global_data = load_processed_data("global", "global")

    demographic_data = {
        category: {
            group: load_processed_data(category, group)
            for group in groups
        }
        for category, groups in get_demographic_masks(
            global_data["train"]
        ).items()
    }

    return global_data, demographic_data

def train_models(train_df):

    # Separate features and target
    X_train, y_train = separate_features_target(train_df)

    # Scale features for Logistic Regression
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)

    # Train Logistic Regression
    log_reg = LogisticRegression(
        max_iter=1000,
        random_state=42
    )
    log_reg.fit(X_train_scaled, y_train)

    # Train Gradient Boosting
    gradient_boosting = GradientBoostingClassifier(
        random_state=42
    )
    gradient_boosting.fit(X_train, y_train)

    # Train Naive Bayes (unscaled features, same as Gradient Boosting)
    naive_bayes = GaussianNB()
    naive_bayes.fit(X_train, y_train)

    return {
        "log_reg": log_reg,
        "gradient_boosting": gradient_boosting,
        "naive_bayes": naive_bayes,
        "scaler": scaler
    }

def train_demographic_models(demographic_data):

    demographic_models = {}

    for category, groups in demographic_data.items():
        demographic_models[category] = {}

        for group, datasets in groups.items():
            demographic_models[category][group] = train_models(
                datasets["train"]
            )

            print(f"Trained models for {category}: {group}")

    return demographic_models

def prepare_features(models, df):
    X, y = separate_features_target(df)

    X_scaled = models["scaler"].transform(X)

    return X_scaled, X, y

def predict_uncalibrated(models, df):
    X_scaled, X, _ = prepare_features(models, df)

    return {
        "log_reg_uncalibrated": models["log_reg"].predict_proba(
            X_scaled
        )[:, 1],

        "gb_uncalibrated": models["gradient_boosting"].predict_proba(
            X
        )[:, 1],

        "nb_uncalibrated": models["naive_bayes"].predict_proba(
            X
        )[:, 1]
    }

