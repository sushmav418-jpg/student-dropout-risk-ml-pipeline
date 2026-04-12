import pandas as pd
from src.preprocessing import clean_data, feature_engineering


def test_clean_data():
    sample = pd.DataFrame({
        "Target": ["Dropout", "Graduate"],
        "Tuition fees up to date": [1, 0],
        "Scholarship holder": [0, 1]
    })

    cleaned = clean_data(sample)

    assert "Target" in cleaned.columns
    assert cleaned["Target"].isin([0, 1]).all()


def test_feature_engineering():
    sample = pd.DataFrame({
        "Curricular units 1st sem (approved)": [5],
        "Curricular units 1st sem (enrolled)": [6],
        "Curricular units 2nd sem (approved)": [4],
        "Curricular units 2nd sem (enrolled)": [6],
        "Curricular units 2nd sem (grade)": [13],
        "Curricular units 1st sem (grade)": [12],
        "Tuition fees up to date": [1],
        "Scholarship holder": [0]
    })

    engineered = feature_engineering(sample)

    assert "approval_rate_1" in engineered.columns
    assert "approval_rate_2" in engineered.columns
    assert "grade_improvement" in engineered.columns
    assert "financial_stress" in engineered.columns