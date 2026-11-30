import pandas as pd
from ucimlrepo import fetch_ucirepo
from pathlib import Path

# Define the project root directory
PROJECT_ROOT = Path(__file__).resolve().parent.parent

# Path to the raw dataset
RAW_DATA_PATH = (
    PROJECT_ROOT / "data" / "raw" / "diabetes_health_indicators.csv"
)

def download_dataset():

    # Download the dataset from UCI
    cdc_diabetes = fetch_ucirepo(id=891)

    # Separate features and target
    X = cdc_diabetes.data.features
    y = cdc_diabetes.data.targets

    # Combine into one dataframe
    df = pd.concat([X, y], axis=1)

    # Create the raw data directory if needed
    RAW_DATA_PATH.parent.mkdir(parents=True, exist_ok=True)

    # Save the original dataset
    df.to_csv(RAW_DATA_PATH, index=False)

    return df


def add_demographic_groups(df):

    # Create a copy to preserve the original dataframe
    df = df.copy()

    # Age groups
    df["Age_Groups"] = pd.cut(
        df["Age"],
        bins=[0, 4, 8, 13],
        labels=["Younger Adult", "Middle Age", "Older"]
    )

    # Income groups
    df["Income_Groups"] = pd.cut(
        df["Income"],
        bins=[0, 3, 6, 8],
        labels=["Lower Income", "Middle Income", "Higher Income"]
    )

    # Education groups
    df["Education_Groups"] = pd.cut(
        df["Education"],
        bins=[0, 3, 4, 6],
        labels=[
            "Below High School",
            "High School",
            "Some College or Higher"
        ]
    )

    # Sex groups
    df["Sex_Group"] = df["Sex"].map({
        0: "Female",
        1: "Male"
    })

    return df

if __name__ == "__main__":
    df = download_dataset()

    print("Dataset downloaded successfully.")