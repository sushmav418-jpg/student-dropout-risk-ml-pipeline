# student-dropout-risk-ml-pipeline
End-to-end machine learning pipeline to predict student dropout risk using XGBoost, MLflow, FastAPI, Docker, and AWS.
# Student Dropout Risk Prediction (End-to-End ML Pipeline)

This project implements an **end-to-end machine learning pipeline** to predict students at risk of dropping out based on academic and behavioral features.

The system includes **data analysis, feature engineering, model training, experiment tracking, and deployment using FastAPI and Docker.**

---

## Problem Statement

Educational institutions often struggle to identify students who are at risk of dropping out.
This project builds a machine learning system that predicts dropout risk using historical student performance data.

---

## Dataset

UCI Student Performance Dataset.

Features include:

* Age
* Study time
* Number of failures
* Absences
* Grades (G1, G2)
* Demographic information

A **dropout risk label** was engineered using academic indicators such as failures, absences, and final grades.

---

## Tech Stack

* Python
* Pandas
* XGBoost
* Scikit-Learn
* MLflow
* FastAPI
* Docker
* AWS (for deployment)

---

## Project Architecture

Dataset
↓
Data Cleaning & Feature Engineering
↓
Model Training (XGBoost)
↓
Experiment Tracking (MLflow)
↓
Model Serialization (Joblib)
↓
FastAPI Inference API
↓
Docker Containerization
↓
AWS Deployment

---

## API Endpoint

POST `/predict`

Example request:

```
{
  "age": 17,
  "studytime": 2,
  "failures": 1,
  "absences": 5,
  "G1": 12,
  "G2": 11
}
```

Example response:

```
{
  "dropout_probability": 0.28,
  "risk_level": "Low"
}
```

---

## How to Run the Project

Install dependencies

```
pip install -r requirements.txt
```

Train the model

```
python src/train.py
```

Run FastAPI server

```
uvicorn api.main:app --reload
```

Access API docs:

```
http://127.0.0.1:8000/docs
```

---

## Future Improvements

* Model monitoring
* Automated retraining pipeline
* Kubernetes deployment
* Data drift detection

---

## Author

Sushma Venkatesh
B.Tech Computer Science Engineering
