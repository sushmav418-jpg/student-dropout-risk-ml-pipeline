from fastapi.testclient import TestClient
from api.main import app, load_artifacts

load_artifacts()
client = TestClient(app)
payload = {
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
}
response = client.post("/predict", json=payload)
print(response.status_code)
print(response.text)
print(response.json() if response.status_code == 200 else response.text)
