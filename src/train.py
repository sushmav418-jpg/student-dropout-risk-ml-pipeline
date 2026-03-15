import pandas as pd
import numpy as np
import mlflow
import mlflow.sklearn
import mlflow.lightgbm
import mlflow.xgboost
from sklearn.metrics import (
    accuracy_score, f1_score, roc_auc_score,
    classification_report, confusion_matrix
)
from lightgbm import LGBMClassifier
from xgboost import XGBClassifier
from sklearn.model_selection import cross_val_score
import joblib
import os
from preprocessing import clean_data, feature_engineering, split_and_scale

# ─── MLflow Setup ────────────────────────────────────────
mlflow.set_tracking_uri("http://localhost:5000")  # local MLflow server
EXPERIMENT_NAME = "student-dropout-prediction"
mlflow.set_experiment(EXPERIMENT_NAME)

def train_lightgbm(X_train, X_test, y_train, y_test):
    """Train LightGBM with MLflow tracking"""
    
    params = {
        "n_estimators": 300,
        "learning_rate": 0.05,
        "max_depth": 6,
        "num_leaves": 50,
        "min_child_samples": 20,
        "subsample": 0.8,
        "colsample_bytree": 0.8,
        "reg_alpha": 0.1,
        "reg_lambda": 0.1,
        "class_weight": "balanced",
        "random_state": 42,
        "n_jobs": -1
    }
    
    with mlflow.start_run(run_name="LightGBM"):
        # Log params
        mlflow.log_params(params)
        mlflow.log_param("model_type", "LightGBM")
        
        # Train
        model = LGBMClassifier(**params)
        model.fit(
            X_train, y_train,
            eval_set=[(X_test, y_test)],
            callbacks=[lgb.early_stopping(50), lgb.log_evaluation(50)]
        )
        
        # Evaluate
        y_pred = model.predict(X_test)
        y_proba = model.predict_proba(X_test)[:, 1]
        
        metrics = {
            "accuracy": accuracy_score(y_test, y_pred),
            "f1_score": f1_score(y_test, y_pred),
            "roc_auc": roc_auc_score(y_test, y_proba),
        }
        
        mlflow.log_metrics(metrics)
        
        # Log feature importances
        feature_imp = pd.Series(
            model.feature_importances_, index=X_train.columns
        ).sort_values(ascending=False)
        mlflow.log_text(feature_imp.to_string(), "feature_importance.txt")
        
        # Log model
        mlflow.lightgbm.log_model(model, "lgbm_model")
        
        print("\n📊 LightGBM Results:")
        print(f"  Accuracy : {metrics['accuracy']:.4f}")
        print(f"  F1 Score : {metrics['f1_score']:.4f}")
        print(f"  ROC-AUC  : {metrics['roc_auc']:.4f}")
        print(classification_report(y_test, y_pred))
        
        return model, metrics

def train_xgboost(X_train, X_test, y_train, y_test):
    """Train XGBoost with MLflow tracking"""
    
    params = {
        "n_estimators": 300,
        "learning_rate": 0.05,
        "max_depth": 6,
        "subsample": 0.8,
        "colsample_bytree": 0.8,
        "reg_alpha": 0.1,
        "reg_lambda": 1.0,
        "scale_pos_weight": len(y_train[y_train==0]) / len(y_train[y_train==1]),
        "use_label_encoder": False,
        "eval_metric": "auc",
        "random_state": 42,
        "n_jobs": -1
    }
    
    with mlflow.start_run(run_name="XGBoost"):
        mlflow.log_params(params)
        mlflow.log_param("model_type", "XGBoost")
        
        model = XGBClassifier(**params)
        model.fit(
            X_train, y_train,
            eval_set=[(X_test, y_test)],
            verbose=50,
            early_stopping_rounds=50
        )
        
        y_pred = model.predict(X_test)
        y_proba = model.predict_proba(X_test)[:, 1]
        
        metrics = {
            "accuracy": accuracy_score(y_test, y_pred),
            "f1_score": f1_score(y_test, y_pred),
            "roc_auc": roc_auc_score(y_test, y_proba),
        }
        
        mlflow.log_metrics(metrics)
        mlflow.xgboost.log_model(model, "xgb_model")
        
        print("\n📊 XGBoost Results:")
        print(f"  Accuracy : {metrics['accuracy']:.4f}")
        print(f"  F1 Score : {metrics['f1_score']:.4f}")
        print(f"  ROC-AUC  : {metrics['roc_auc']:.4f}")
        
        return model, metrics

def select_and_save_best(lgbm_model, lgbm_metrics, xgb_model, xgb_metrics):
    """Select best model based on ROC-AUC and save"""
    
    if lgbm_metrics["roc_auc"] >= xgb_metrics["roc_auc"]:
        best_model = lgbm_model
        best_name = "LightGBM"
    else:
        best_model = xgb_model
        best_name = "XGBoost"
    
    joblib.dump(best_model, "models/model.pkl")
    print(f"\n✅ Best model: {best_name} → saved to models/model.pkl")
    return best_model

if __name__ == "__main__":
    # Load & process data
    df = pd.read_csv("data/processed/student_clean.csv")
    X_train, X_test, y_train, y_test = split_and_scale(df)
    
    # Train both models
    lgbm_model, lgbm_metrics = train_lightgbm(X_train, X_test, y_train, y_test)
    xgb_model, xgb_metrics = train_xgboost(X_train, X_test, y_train, y_test)
    
    # Save best
    select_and_save_best(lgbm_model, lgbm_metrics, xgb_model, xgb_metrics)