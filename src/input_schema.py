YES_NO = {
    0: "No",
    1: "Yes"
}

BINARY_FEATURES = {
    "HighBP": "Have you been told you have high blood pressure?",
    "HighChol": "Have you been told you have high cholesterol?",
    "CholCheck": "Have you had a cholesterol check in the past 5 years?",
    "Smoker": "Have you smoked at least 100 cigarettes in your lifetime?",
    "Stroke": "Have you ever had a stroke?",
    "HeartDiseaseorAttack": "Have you had coronary heart disease or a heart attack?",
    "PhysActivity": "Have you exercised outside of work in the past 30 days?",
    "Fruits": "Do you consume fruit at least once per day?",
    "Veggies": "Do you consume vegetables at least once per day?",
    "HvyAlcoholConsump": "Do you meet the survey's heavy drinking definition?",
    "AnyHealthcare": "Do you have healthcare coverage?",
    "NoDocbcCost": "Have costs prevented you from seeing a doctor in the past year?",
    "DiffWalk": "Do you have serious difficulty walking or climbing stairs?"
}

SEX_OPTIONS = {
    0: "Female",
    1: "Male"
}

AGE_OPTIONS = {
    1: "18-24",
    2: "25-29",
    3: "30-34",
    4: "35-39",
    5: "40-44",
    6: "45-49",
    7: "50-54",
    8: "55-59",
    9: "60-64",
    10: "65-69",
    11: "70-74",
    12: "75-79",
    13: "80 or older"
}

EDUCATION_OPTIONS = {
    1: "No schooling or kindergarten only",
    2: "Grades 1-8",
    3: "Some high school",
    4: "High school graduate or GED",
    5: "Some college or technical school",
    6: "Four or more years of college"
}

INCOME_OPTIONS = {
    1: "Less than $10,000",
    2: "$10,000-$14,999",
    3: "$15,000-$19,999",
    4: "$20,000-$24,999",
    5: "$25,000-$34,999",
    6: "$35,000-$49,999",
    7: "$50,000-$74,999",
    8: "$75,000 or more"
}

GENERAL_HEALTH_OPTIONS = {
    1: "Excellent",
    2: "Very good",
    3: "Good",
    4: "Fair",
    5: "Poor"
}


# Numerical values based on dataset constraints
NUMERICAL_FEATURES = {
    "BMI": {
        "label": "Body Mass Index (BMI)",
        "min": 12,
        "max": 98,
        "step": 1
    },
    "MentHlth": {
        "label": "Days of poor mental health in the past 30 days",
        "min": 0,
        "max": 30,
        "step": 1
    },
    "PhysHlth": {
        "label": "Days of poor physical health in the past 30 days",
        "min": 0,
        "max": 30,
        "step": 1
    }
}

CATEGORICAL_FEATURES = {
    "Sex": {
        "label": "Sex",
        "options": SEX_OPTIONS
    },
    "Age": {
        "label": "Age",
        "options": AGE_OPTIONS
    },
    "Education": {
        "label": "Education level",
        "options": EDUCATION_OPTIONS
    },
    "Income": {
        "label": "Annual household income",
        "options": INCOME_OPTIONS
    },
    "GenHlth": {
        "label": "General health",
        "options": GENERAL_HEALTH_OPTIONS
    }
}

MODEL_OPTIONS = {
    "log_reg": "Logistic Regression",
    "gradient_boosting": "Gradient Boosting",
    "naive_bayes": "Naive Bayes"
}

DEMOGRAPHIC_OPTIONS = {
    "sex": "Sex",
    "age": "Age",
    "income": "Income",
    "education": "Education"
}