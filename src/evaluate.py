import joblib
import pandas as pd
from sklearn.metrics import classification_report, roc_auc_score


def evaluate_model():

    model = joblib.load("models/model.pkl")

    df = pd.read_csv("data/processed/student_clean.csv")

    X = df.drop("Target", axis=1)
    y = df["Target"]

    preds = model.predict(X)
    prob = model.predict_proba(X)[:, 1]

    print("ROC-AUC:", roc_auc_score(y, prob))
    print(classification_report(y, preds))


if __name__ == "__main__":
    evaluate_model()