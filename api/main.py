from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
import joblib
import numpy as np
import pandas as pd
import uvicorn
import os
from .schema import StudentFeatures, PredictionResponse

app = FastAPI(
    title="🎓 Student Dropout Prediction API",
    description="Predict which students are at risk of dropping out",
    version="1.0.0"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"]
)

# Global variables for model artifacts
model = None
scaler = None
feature_names = None

# ─── Load model & scaler at startup ─────────────────────
@app.on_event("startup")
def load_artifacts():
    global model, scaler, feature_names
    try:
        model = joblib.load("models/model.pkl")
        scaler = joblib.load("models/scaler.pkl")
        feature_names = joblib.load("models/feature_names.pkl")
        print("✅ Model loaded successfully")
    except Exception as e:
        print(f"❌ Failed to load model: {e}")
        raise

# ─── Health Check ────────────────────────────────────────
@app.get("/health")
def health():
    return {"status": "healthy", "model": "loaded"}

# ─── Predict Endpoint ────────────────────────────────────
@app.post("/predict", response_model=PredictionResponse)
def predict(student: StudentFeatures, student_id: str = "STU001"):
    if model is None or scaler is None or feature_names is None:
        raise HTTPException(status_code=500, detail="Model not loaded")

    try:
        # Build input dict matching training features
        input_dict = {
            "Marital status": 1,  # Default single
            "Application mode": student.Application_mode,
            "Application order": student.Application_order,
            "Course": student.Course,
            "Daytime/evening attendance\t": student.Daytime_evening_attendance,
            "Previous qualification": student.Previous_qualification,
            "Previous qualification (grade)": 0,  # Not provided in API
            "Nacionality": student.Nationality,
            "Mother's qualification": student.Mothers_qualification,
            "Father's qualification": student.Fathers_qualification,
            "Mother's occupation": student.Mothers_occupation,
            "Father's occupation": student.Fathers_occupation,
            "Admission grade": 0,  # Not provided in API
            "Displaced": student.Displaced,
            "Educational special needs": student.Educational_special_needs,
            "Debtor": student.Debtor,
            "Tuition fees up to date": student.Tuition_fees_up_to_date,
            "Gender": student.Gender,
            "Scholarship holder": student.Scholarship_holder,
            "Age at enrollment": student.Age_at_enrollment,
            "International": student.International,
            "Curricular units 1st sem (credited)": 0,  # Not provided in API
            "Curricular units 1st sem (enrolled)": student.Curricular_units_1st_sem_enrolled,
            "Curricular units 1st sem (evaluations)": 0,  # Not provided in API
            "Curricular units 1st sem (approved)": student.Curricular_units_1st_sem_approved,
            "Curricular units 1st sem (grade)": student.Curricular_units_1st_sem_grade,
            "Curricular units 1st sem (without evaluations)": 0,  # Not provided in API
            "Curricular units 2nd sem (credited)": 0,  # Not provided in API
            "Curricular units 2nd sem (enrolled)": student.Curricular_units_2nd_sem_enrolled,
            "Curricular units 2nd sem (evaluations)": 0,  # Not provided in API
            "Curricular units 2nd sem (approved)": student.Curricular_units_2nd_sem_approved,
            "Curricular units 2nd sem (grade)": student.Curricular_units_2nd_sem_grade,
            "Curricular units 2nd sem (without evaluations)": 0,  # Not provided in API
            "Unemployment rate": student.Unemployment_rate,
            "Inflation rate": student.Inflation_rate,
            "GDP": student.GDP,
            # Engineered features
            "approval_rate_1": student.Curricular_units_1st_sem_approved / (student.Curricular_units_1st_sem_enrolled + 1),
            "approval_rate_2": student.Curricular_units_2nd_sem_approved / (student.Curricular_units_2nd_sem_enrolled + 1),
            "grade_improvement": student.Curricular_units_2nd_sem_grade - student.Curricular_units_1st_sem_grade,
            "financial_stress": (0 if student.Tuition_fees_up_to_date == 1 else 1) + (0 if student.Scholarship_holder == 1 else 1)
        }
        
        input_df = pd.DataFrame([input_dict])
        input_df = input_df.reindex(columns=feature_names, fill_value=0)
        input_scaled = scaler.transform(input_df)
        
        proba = model.predict_proba(input_scaled)[0][1]
        
        # Risk levels
        if proba >= 0.75:
            risk_level = "HIGH"
            recommendation = "Immediate intervention needed. Connect with academic counselor."
        elif proba >= 0.50:
            risk_level = "MEDIUM"
            recommendation = "Monitor closely. Schedule check-in meeting."
        elif proba >= 0.25:
            risk_level = "LOW"
            recommendation = "Keep encouraging. Provide resources proactively."
        else:
            risk_level = "MINIMAL"
            recommendation = "Student on track. No immediate action needed."
        
        return PredictionResponse(
            student_id=student_id,
            dropout_probability=round(float(proba), 4),
            at_risk=bool(proba >= 0.5),
            risk_level=risk_level,
            recommendation=recommendation
        )
    
    except Exception as e:
        import traceback
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=str(e))

# ─── Batch Predict ───────────────────────────────────────
@app.post("/predict/batch")
def predict_batch(students: list[StudentFeatures]):
    results = [predict(s, f"STU{i:03d}") for i, s in enumerate(students, 1)]
    at_risk_count = sum(1 for r in results if r.at_risk)
    return {
        "total_students": len(results),
        "at_risk_count": at_risk_count,
        "at_risk_percentage": round(at_risk_count / len(results) * 100, 2),
        "predictions": results
    }

if __name__ == "__main__":
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)