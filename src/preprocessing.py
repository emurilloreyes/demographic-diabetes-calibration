from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

PROJECT_ROOT = Path(__file__).resolve().parent.parent

RAW_DATA_PATH = PROJECT_ROOT / "data" / "raw" / "diabetes_health_indicators.csv"
PROCESSED_DATA_PATH = PROJECT_ROOT / "data" / "processed"

TARGET = "Diabetes_binary"

def load_dataset():
    return pd.read_csv(RAW_DATA_PATH)

def split_dataset(df):
    # Split into 60% training and 40% temporary data
    train, temp = train_test_split(
        df,
        test_size=0.40,
        random_state=42,
        stratify=df[TARGET]
    )

    # Split temporary data into calibration and testing
    cal, test = train_test_split(
        temp,
        test_size=0.50,
        random_state=42,
        stratify=temp[TARGET]
    )

    return {
            "train": train,
            "cal": cal,
            "test": test
        }

def separate_features_target(df):
    X = df.drop(columns=[TARGET])
    y = df[TARGET]

    return X, y

def get_demographic_masks(df):
    return {
        "sex": {
            "female": df["Sex"] == 0,
            "male": df["Sex"] == 1
        },

        "age": {
            "younger_adult": df["Age"].between(1, 4),
            "middle_age": df["Age"].between(5, 8),
            "older": df["Age"].between(9, 13)
        },

        "income": {
            "lower_income": df["Income"].between(1, 3),
            "middle_income": df["Income"].between(4, 6),
            "higher_income": df["Income"].between(7, 8)
        },

        "education": {
            "below_high_school": df["Education"].between(1, 3),
            "high_school": df["Education"] == 4,
            "some_college_or_higher": df["Education"].between(5, 6)
        }
    }

def create_demographic_datasets(global_splits):
    datasets = {
        "global": {
            "global": global_splits
        }
    }

    # Iterate through train, calibration, and test
    for split, df in global_splits.items():

        # Retrieve the demographic filters
        for category, groups in get_demographic_masks(df).items():

            if category not in datasets:
                datasets[category] = {}

            for group, mask in groups.items():

                if group not in datasets[category]:
                    datasets[category][group] = {}

                # Store the filtered dataframe
                datasets[category][group][split] = df[mask].copy()

    return datasets

def save_datasets(datasets):
    for category, groups in datasets.items():

        category_dir = PROCESSED_DATA_PATH / category
        category_dir.mkdir(parents=True, exist_ok=True)

        for group, splits in groups.items():

            for split, df in splits.items():

                df.to_csv(
                    category_dir / f"{group}_{split}.csv",
                    index=False
                )
                
def print_dataset_summary(datasets):
    split_names = {
        "train": "Training",
        "cal": "Calibration",
        "test": "Testing"
    }

    for category, groups in datasets.items():
        print(f"\n{category.upper()}")

        for group, splits in groups.items():
            print(f"\n{group.replace('_', ' ').title()}")

            for split, df in splits.items():

                rate = df[TARGET].mean() * 100

                print(
                    f"{split_names[split]}: {len(df)} observations | "
                    f"Diabetes rate: {rate:.2f}%"
                )

def main():
    df = load_dataset()

    global_splits = split_dataset(df)

    datasets = create_demographic_datasets(global_splits)

    print_dataset_summary(datasets)

    save_datasets(datasets)


if __name__ == "__main__":
    main()