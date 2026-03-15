import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
import joblib
import os

def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """Clean and prepare raw dataframe"""
    
    # 1. Drop duplicates
    df = df.drop_duplicates()
    
    # 2. Handle missing values
    df = df.dropna()
    
    # 3. Binarize target: Dropout=1, others=0
    df["Target"] = df["Target"].apply(lambda x: 1 if x == "Dropout" else 0)
    
    # 4. Remove outliers using IQR for numerical columns
    num_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    num_cols = [c for c in num_cols if c != "Target"]
    
    for col in num_cols:
        Q1 = df[col].quantile(0.01)
        Q3 = df[col].quantile(0.99)
        df = df[(df[col] >= Q1) & (df[col] <= Q3)]
    
    return df

def feature_engineering(df: pd.DataFrame) -> pd.DataFrame:
    """Create new features"""
    
    # Approval rate in 1st semester
    df["approval_rate_1"] = df["Curricular units 1st sem (approved)"] / (
        df["Curricular units 1st sem (enrolled)"] + 1
    )
    
    # Approval rate in 2nd semester
    df["approval_rate_2"] = df["Curricular units 2nd sem (approved)"] / (
        df["Curricular units 2nd sem (enrolled)"] + 1
    )
    
    # Grade improvement between semesters
    df["grade_improvement"] = (
        df["Curricular units 2nd sem (grade)"] - df["Curricular units 1st sem (grade)"]
    )
    
    # Financial stress indicator
    df["financial_stress"] = (
        df["Tuition fees up to date"].apply(lambda x: 0 if x == 1 else 1) +
        df["Scholarship holder"].apply(lambda x: 0 if x == 1 else 1)
    )
    
    return df

def split_and_scale(df: pd.DataFrame, test_size=0.2, random_state=42):
    """Split and scale data"""
    
    X = df.drop("Target", axis=1)
    y = df["Target"]
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )
    
    scaler = StandardScaler()
    X_train_scaled = pd.DataFrame(
        scaler.fit_transform(X_train), columns=X_train.columns
    )
    X_test_scaled = pd.DataFrame(
        scaler.transform(X_test), columns=X_test.columns
    )
    
    # Save scaler
    os.makedirs("models", exist_ok=True)
    joblib.dump(scaler, "models/scaler.pkl")
    joblib.dump(list(X_train.columns), "models/feature_names.pkl")
    
    return X_train_scaled, X_test_scaled, y_train, y_test

if __name__ == "__main__":
    df = pd.read_csv("data/raw/student_data.csv", delimiter=";")
    df = clean_data(df)
    df = feature_engineering(df)
    df.to_csv("data/processed/student_clean.csv", index=False)
    print("Preprocessing complete. Shape:", df.shape)
    print("Dropout rate:", df["Target"].mean())