
from fastapi.testclient import TestClient

from api.app import app

client = TestClient(app)


# Exemple de données d'un étudiant
student_data = {
    "school": "GP",
    "sex": "F",
    "age": 18,
    "address": "U",
    "famsize": "GT3",
    "Pstatus": "T",
    "Medu": 4,
    "Fedu": 4,
    "Mjob": "at_home",
    "Fjob": "teacher",
    "reason": "course",
    "guardian": "mother",
    "traveltime": 2,
    "studytime": 2,
    "failures": 0,
    "schoolsup": "yes",
    "famsup": "no",
    "paid": "no",
    "activities": "no",
    "nursery": "yes",
    "higher": "yes",
    "internet": "yes",
    "romantic": "no",
    "famrel": 4,
    "freetime": 3,
    "goout": 3,
    "Dalc": 1,
    "Walc": 1,
    "health": 3,
    "absences": 2
}


# ==========================================
# TEST 1 : Vérifier le fonctionnement de l'API
# ==========================================

def test_health():

    response = client.get("/health")

    assert response.status_code == 200

    data = response.json()

    assert data["status"] == "ok"
    assert data["model_loaded"] is True


# ==========================================
# TEST 2 : Vérifier la prédiction
# ==========================================

def test_predict():

    response = client.post(
        "/predict",
        json=student_data
    )

    assert response.status_code == 200

    data = response.json()

    assert data["prediction"] in [0, 1]
    assert data["result"] in ["Réussite", "Échec"]


# ==========================================
# TEST 3 : Vérifier la validation des données
# ==========================================

def test_predict_invalid_age():

    invalid_data = student_data.copy()
    invalid_data["age"] = 30

    response = client.post(
        "/predict",
        json=invalid_data
    )

    assert response.status_code == 422
