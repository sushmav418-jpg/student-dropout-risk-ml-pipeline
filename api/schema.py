from pydantic import BaseModel, Field

class StudentFeatures(BaseModel):
    Age_at_enrollment: int = Field(..., example=20)
    Application_mode: int = Field(..., example=1)
    Application_order: int = Field(..., example=1)
    Course: int = Field(..., example=9254)
    Daytime_evening_attendance: int = Field(..., example=1)
    Previous_qualification: int = Field(..., example=1)
    Nationality: int = Field(..., example=1)
    Mothers_qualification: int = Field(..., example=1)
    Fathers_qualification: int = Field(..., example=1)
    Mothers_occupation: int = Field(..., example=1)
    Fathers_occupation: int = Field(..., example=1)
    Displaced: int = Field(..., example=0)
    Educational_special_needs: int = Field(..., example=0)
    Debtor: int = Field(..., example=0)
    Tuition_fees_up_to_date: int = Field(..., example=1)
    Gender: int = Field(..., example=1)
    Scholarship_holder: int = Field(..., example=0)
    International: int = Field(..., example=0)
    Curricular_units_1st_sem_enrolled: int = Field(..., example=6)
    Curricular_units_1st_sem_approved: int = Field(..., example=5)
    Curricular_units_1st_sem_grade: float = Field(..., example=13.5)
    Curricular_units_2nd_sem_enrolled: int = Field(..., example=6)
    Curricular_units_2nd_sem_approved: int = Field(..., example=5)
    Curricular_units_2nd_sem_grade: float = Field(..., example=13.0)
    Unemployment_rate: float = Field(..., example=10.8)
    Inflation_rate: float = Field(..., example=1.4)
    GDP: float = Field(..., example=1.74)

class PredictionResponse(BaseModel):
    student_id: str
    dropout_probability: float
    at_risk: bool
    risk_level: str
    recommendation: str