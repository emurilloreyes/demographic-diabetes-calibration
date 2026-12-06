# Demographic-Wise Calibration of Diabetes Risk Predictions

**ECS 171 — Machine Learning | University of California, Davis**

[Launch the interactive web demo](https://demographic-diabetes-calibration.streamlit.app/)

## Overview

This project investigates whether machine learning models produce reliable diabetes probability estimates across demographic groups and whether demographic-specific training or calibration improves upon globally trained models.

A well-calibrated model should assign probabilities that correspond to observed outcomes. For example, among individuals assigned a probability of 0.20, approximately 20% should have a positive diabetes label. A model that is well-calibrated across the overall population may not necessarily be well-calibrated within each demographic group.

We compare three modeling approaches, two probability calibration methods, and three classification algorithms. We also investigate how the amount of training and calibration data affects the benefits of demographic specialization.

## Research Questions

- Do globally trained models achieve similar probability accuracy across demographic groups?
- Can global calibration reduce subgroup miscalibration, or does demographic-specific calibration provide additional benefits?
- Does demographic-specific training improve probability calibration enough to justify the reduction in available training data?
- How do calibration methods and dataset sizes influence probability estimation and predictive performance?

## Dataset

The project uses the [CDC Diabetes Health Indicators dataset](https://archive.ics.uci.edu/dataset/891/cdc+diabetes+health+indicators) from the UC Irvine Machine Learning Repository.

The dataset contains 21 features covering demographic characteristics, health indicators, and lifestyle factors. The binary target, `Diabetes_binary`, indicates diabetes status in the dataset.

We evaluate four demographic categories: sex, age, income, and education. The data is divided into training (60%), calibration (20%), and testing (20%) sets using a stratified split with a random seed of 42. Models are fitted on the training set, calibrators on the separate calibration set, and final performance is evaluated on held-out test data.

See [data/README.md](data/README.md) for dataset documentation. Raw datasets and intermediate processed datasets are excluded from version control; saved prediction results required by the web demo are included.

## Methodology

### Classification Models

- Logistic Regression (with standardized features)
- Gradient Boosting
- Gaussian Naive Bayes

### Probability Calibration

Each algorithm is evaluated using uncalibrated probabilities and two post-training calibration methods:

- **Platt scaling (sigmoid):** Fits a sigmoid mapping to the model's scores using calibration data.
- **Isotonic regression:** Fits a nondecreasing mapping without assuming a sigmoid shape.

### Modeling Approaches

| Approach | Model training | Probability calibration |
| --- | --- | --- |
| Global | Entire training population | Entire calibration population |
| Demographic | Individual demographic subgroup | Same demographic subgroup |
| Global with demographic-specific calibration | Entire training population | Individual demographic subgroup |

All three approaches are evaluated on the corresponding held-out subgroup test data to enable direct comparisons. Uncalibrated baselines are also included.

### Evaluation

- **Brier Score:** Measures mean squared error between predicted probabilities and observed binary outcomes (lower is better).
- **ROC-AUC:** Measures the ability to distinguish positive and negative outcomes (higher is better).
- **PR-AUC (average precision):** Summarizes precision-recall performance, which is useful for imbalanced outcomes (higher is better).
- **Calibration curves:** Compare predicted probabilities against observed outcome frequencies.
- **Brier Skill Score:** Measures relative improvement in Brier Score against a matched global baseline; positive values indicate improvement.

### Dataset Size Analysis

Additional experiments focus on age subgroups and vary the amount of training data and calibration data separately. These experiments investigate whether demographic-specific approaches can overcome their reduced sample sizes and how calibration methods respond to limited data.

## Key Findings

- Probability calibration improves some models, but the benefits vary by algorithm and calibration method.
- Demographic-specific training and calibration generally produce marginal and inconsistent improvements over global approaches.
- Larger training datasets may help demographic-specific models overcome their sample-size disadvantage, but additional data does not guarantee better performance than a global model.
- The effectiveness of specialization depends on factors including model flexibility, subgroup sample size, outcome prevalence, and the amount of calibration data available.

Overall, demographic-specific modeling and calibration are not universally beneficial. Their effectiveness should be evaluated empirically rather than assumed.

## Interactive Web Demo

The [Streamlit application](https://demographic-diabetes-calibration.streamlit.app/) provides three interactive research tools:

| Page | Description |
| --- | --- |
| Prediction Explorer | Enter a sample health profile and compare predicted probabilities across modeling approaches and calibration methods. |
| Model Performance | Explore subgroup-level evaluation metrics, calibration curves, and comparisons between global and demographic-specific approaches. |
| Dataset Size Analysis | Investigate how training and calibration dataset sizes influence model performance and relative improvements. |

The application uses saved models and experimental results rather than retraining models during use.

**Disclaimer:** This application is an educational research demonstration. Its probabilities describe diabetes classification based on survey-derived data, not clinically validated future diabetes risk. It is not intended for diagnosis or medical decision-making.

## Repository Structure

```text
.
├── app.py                 # Streamlit application entry point and navigation
├── overview.py            # Web demo overview
├── pages/                 # Interactive web demo pages
├── .streamlit/            # Application theme configuration
├── data/                  # Dataset documentation and saved predictions
├── notebooks/             # Data exploration, preprocessing, and experiments
├── src/                   # Reusable training, calibration, evaluation, and inference code
├── models/                # Saved model and calibration artifacts
├── results/               # Experimental results, including learning curves
├── reports/               # Project reports
└── requirements.txt       # Python dependencies
```

## Running the Demo Locally

The hosted web demo can be used directly without installing anything. To run the application locally, clone the repository and open its root directory.

Create a virtual environment using a compatible Python version (Python 3.10–3.13 for the pinned NumPy and SciPy versions; prefer the version used to train and test the saved models):

```bash
python -m venv .venv
```

Activate the environment:

**macOS/Linux:**

```bash
source .venv/bin/activate
```

**Windows (PowerShell):**

```powershell
.venv\Scripts\Activate.ps1
```

Install dependencies and launch the application:

```bash
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

The saved models, prediction CSVs, and learning curve results are required for the demo. Reproducing the training experiments separately requires the original dataset and preprocessing steps documented in the notebooks.

## References

- Niculescu-Mizil, A., & Caruana, R. (2005). [Predicting Good Probabilities with Supervised Learning](https://doi.org/10.1145/1102351.1102430). Proceedings of the 22nd International Conference on Machine Learning.
- CDC Diabetes Health Indicators. [UCI Machine Learning Repository](https://archive.ics.uci.edu/dataset/891/cdc+diabetes+health+indicators).

## Team

- Eduardo Murillo Reyes
- Zaid Khan
- Raymond Yu
