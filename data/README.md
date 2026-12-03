# Dataset Documentation

## Data Source

This project uses the **CDC Diabetes Health Indicators** dataset, available through the [UCI Machine Learning Repository](https://archive.ics.uci.edu/dataset/891/cdc+diabetes+health+indicators).

The dataset contains survey-based health, lifestyle, and demographic indicators used to investigate diabetes classification and probability calibration.

- **Target variable:** `Diabetes_binary`
- **Number of features:** 21
- **Task:** Binary classification and probability estimation

## Demographic Groups

The following demographic categories were selected to evaluate differences in model performance and calibration.

| Category | Groups |
|---|---|
| Sex | Female, Male |
| Age | Younger Adult, Middle Age, Older Adult |
| Income | Lower Income, Middle Income, Higher Income |
| Education | Below High School, High School, Some College or Higher |

## Data Preprocessing

The dataset was divided into three separate partitions:

| Partition | Proportion | Purpose |
|---|---:|---|
| Training | 60% | Model fitting |
| Calibration | 20% | Fitting probability calibrators |
| Testing | 20% | Final model evaluation |

Stratified splitting was performed using the target variable with a random seed of 42.

Demographic-specific datasets were generated from these partitions to maintain consistent evaluation samples across modeling approaches.

Feature standardization was applied to logistic regression using statistics learned exclusively from the corresponding training data.

## Directory Structure

```text
data/
├── README.md
├── raw/
│   └── diabetes_health_indicators.csv
└── processed/
    ├── sex/
    ├── age/
    ├── income/
    ├── education/
    └── predictions/
        └── evaluation/
```

- `raw/`: Original dataset downloaded from UCI.
- `processed/`: Generated training, calibration, and testing datasets.
- `predictions/`: Saved test-set labels and predicted probabilities for each modeling and calibration approach.
- `evaluation/`: Saved performance metrics and subgroup comparisons.

## Reproducing the Data

The raw and intermediate processed datasets are excluded from version control to avoid storing unnecessary generated data.

To regenerate these datasets, execute the data exploration and preprocessing notebooks in order:

1. `notebooks/01_data_exploration.ipynb`
2. `notebooks/02_data_preprocessing.ipynb`

The saved prediction files are included in the repository because they are required by the interactive web demo.

Running the web demo does not require downloading the original dataset or retraining the models.

## Limitations

The dataset is based on survey-derived health indicators. The predicted probabilities represent estimates of diabetes status within the context of the dataset and should not be interpreted as clinically validated diagnoses or future diabetes risk assessments.

## Reference

CDC Diabetes Health Indicators. UCI Machine Learning Repository.

https://doi.org/10.24432/C53919