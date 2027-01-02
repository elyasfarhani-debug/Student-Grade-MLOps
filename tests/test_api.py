from fastapi.testclient import TestClient

from api.app import app

client = TestClient(app)

STUDENT = {
    "school": "GP", "sex": "F", "age": 17, "address": "U", "famsize": "GT3",
    "Pstatus": "T", "Medu": 3, "Fedu": 2, "Mjob": "services", "Fjob": "other",
    "reason": "course", "guardian": "mother", "traveltime": 1, "studytime": 3,
    "failures": 0, "schoolsup": "no", "famsup": "yes", "paid": "no",
    "activities": "yes", "nursery": "yes", "higher": "yes", "internet": "yes",
    "romantic": "no", "famrel": 4, "freetime": 3, "goout": 2, "Dalc": 1,
    "Walc": 2, "health": 4, "absences": 4,
}


def test_health():
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["model_loaded"] is True


def test_predict():
    response = client.post("/predict", json=STUDENT)
    assert response.status_code == 200
    assert 0 <= response.json()["predicted_final_grade"] <= 20


def test_invalid_age():
    assert client.post("/predict", json={**STUDENT, "age": 99}).status_code == 422


def test_missing_field():
    data = {k: v for k, v in STUDENT.items() if k != "age"}
    assert client.post("/predict", json=data).status_code == 422
