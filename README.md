# 🎓 Student Dropout Risk Prediction

End-to-end machine learning pipeline to predict student dropout risk using XGBoost, MLflow, FastAPI, Docker, and AWS.
<<<<<<< HEAD

## 📊 Project Overview

This project implements a complete ML pipeline for predicting student dropout risk based on academic and socio-economic factors. The system includes:

- **Data Processing**: Automated data ingestion and preprocessing
- **Model Training**: XGBoost classifier with feature engineering
- **Model Evaluation**: Comprehensive performance metrics
- **API Service**: FastAPI-based REST API for predictions
- **Experiment Tracking**: MLflow integration for model versioning
- **Containerization**: Docker deployment ready
- **Testing**: Complete test suite for validation

## 🚀 Quick Start

### Prerequisites
- Python 3.10+
- pip
- Virtual environment (recommended)

### Local Development

1. **Clone and setup**:
   ```bash
   git clone <repository-url>
   cd student-dropout-risk
   python -m venv venv
   # On Windows: venv\Scripts\activate
   # On Unix/Mac: source venv/bin/activate
   pip install -r requirements.txt
   ```

2. **Train the model**:
   ```bash
   python src/train.py
   ```

3. **Run evaluation**:
   ```bash
   python src/evaluate.py
   ```

4. **Start API server**:
   ```bash
   uvicorn api.main:app --reload
   ```

5. **Run tests**:
   ```bash
   pytest tests/
   ```

## 🐳 Docker Deployment

### Using Docker Compose (Recommended)

1. **Build and run**:
   ```bash
   cd docker
   docker-compose up --build
   ```

2. **Access services**:
   - API: http://localhost:8000
   - MLflow UI: http://localhost:5000
   - API Docs: http://localhost:8000/docs

### Manual Deployment

Run the deployment script:
```bash
# Windows
deploy.bat

# Linux/Mac
chmod +x deploy.sh
./deploy.sh
```

## 🔧 API Usage

### Health Check
```bash
curl http://localhost:8000/health
```

### Make Prediction
```bash
curl -X POST "http://localhost:8000/predict" \
  -H "Content-Type: application/json" \
  -d '{
    "Age_at_enrollment": 20,
    "Application_mode": 1,
    "Application_order": 1,
    "Course": 9254,
    "Daytime_evening_attendance": 1,
    "Previous_qualification": 1,
    "Nationality": 1,
    "Mothers_qualification": 1,
    "Fathers_qualification": 1,
    "Mothers_occupation": 1,
    "Fathers_occupation": 1,
    "Displaced": 0,
    "Educational_special_needs": 0,
    "Debtor": 0,
    "Tuition_fees_up_to_date": 1,
    "Gender": 1,
    "Scholarship_holder": 0,
    "International": 0,
    "Curricular_units_1st_sem_enrolled": 6,
    "Curricular_units_1st_sem_approved": 5,
    "Curricular_units_1st_sem_grade": 13.5,
    "Curricular_units_2nd_sem_enrolled": 6,
    "Curricular_units_2nd_sem_approved": 5,
    "Curricular_units_2nd_sem_grade": 13.0,
    "Unemployment_rate": 10.8,
    "Inflation_rate": 1.4,
    "GDP": 1.74
  }'
```

### Response Format
```json
{
  "student_id": "STU001",
  "dropout_probability": 0.234,
  "at_risk": false,
  "risk_level": "LOW",
  "recommendation": "Monitor closely. Schedule check-in meeting."
}
```

## 📁 Project Structure

```
├── api/                    # FastAPI application
│   ├── main.py            # Main API endpoints
│   ├── schema.py          # Pydantic models
│   └── utils.py           # API utilities
├── src/                   # Source code
│   ├── data_ingestion.py  # Data loading and validation
│   ├── preprocessing.py   # Data cleaning and feature engineering
│   ├── train.py          # Model training pipeline
│   ├── evaluate.py       # Model evaluation
│   └── predict.py        # Prediction utilities
├── models/               # Trained models and artifacts
├── tests/               # Test suite
├── docker/              # Docker configuration
├── mlflow/             # MLflow tracking
├── notebooks/          # Jupyter notebooks for EDA
└── data/               # Data directory
```

## 🧪 Testing

Run the complete test suite:
```bash
pytest tests/ -v
```

Test categories:
- **API Tests**: Health check and prediction endpoints
- **Preprocessing Tests**: Data cleaning and feature engineering

## 📈 Model Performance

Current model (XGBoost):
- **Accuracy**: 85%
- **ROC-AUC**: 0.93
- **F1 Score**: 0.74 (dropout class)

## 🔄 CI/CD Pipeline

The project includes GitHub Actions for automated testing and deployment.

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch
3. Make changes and add tests
4. Run tests: `pytest tests/`
5. Submit a pull request

## 📄 License

MIT License - see LICENSE file for details.
=======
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
>>>>>>> eae0c458ccc71a1b42f84d580d1912ad0cdfe7de
