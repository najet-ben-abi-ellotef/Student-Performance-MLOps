
from pathlib import Path

import pandas as pd
import mlflow
import mlflow.pyfunc

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field


# ==================================================
# 1. CONFIGURATION
# ==================================================

BASE_DIR = Path(__file__).resolve().parent.parent

mlflow.set_tracking_uri(
    f"sqlite:///{(BASE_DIR / 'mlflow.db').as_posix()}"
)

MODEL_NAME = "StudentPerformanceChampion"
MODEL_ALIAS = "champion"

app = FastAPI(
    title="Student Performance API",
    description="API de prédiction de la réussite des étudiants",
    version="1.0.0"
)


# ==================================================
# 2. CHARGEMENT DU MODELE CHAMPION
# ==================================================

model = None

try:
    model_uri = f"models:/{MODEL_NAME}@{MODEL_ALIAS}"

    model = mlflow.pyfunc.load_model(model_uri)

    print("Modèle champion chargé avec succès.")

except Exception as e:
    print(f"Erreur de chargement du modèle : {e}")


# ==================================================
# 3. STRUCTURE DES DONNEES
# ==================================================

class StudentData(BaseModel):

    # Informations personnelles et scolaires
    school: str
    sex: str
    age: int = Field(ge=15, le=22)
    address: str
    famsize: str
    Pstatus: str

    # Education des parents
    Medu: int = Field(ge=0, le=4)
    Fedu: int = Field(ge=0, le=4)

    # Profession et accompagnement
    Mjob: str
    Fjob: str
    reason: str
    guardian: str

    # Habitudes scolaires
    traveltime: int = Field(ge=1, le=4)
    studytime: int = Field(ge=1, le=4)
    failures: int = Field(ge=0, le=4)

    # Aides et activités
    schoolsup: str
    famsup: str
    paid: str
    activities: str
    nursery: str
    higher: str
    internet: str
    romantic: str

    # Vie familiale et habitudes
    famrel: int = Field(ge=1, le=5)
    freetime: int = Field(ge=1, le=5)
    goout: int = Field(ge=1, le=5)
    Dalc: int = Field(ge=1, le=5)
    Walc: int = Field(ge=1, le=5)
    health: int = Field(ge=1, le=5)
    absences: int = Field(ge=0)


# ==================================================
# 4. ENDPOINT HEALTH
# ==================================================

@app.get("/health")
def health():

    return {
        "status": "ok",
        "model_loaded": model is not None,
        "model_name": MODEL_NAME,
        "model_alias": MODEL_ALIAS
    }


# ==================================================
# 5. ENDPOINT PREDICTION
# ==================================================

@app.post("/predict")
def predict(student: StudentData):

    if model is None:
        raise HTTPException(
            status_code=503,
            detail="Le modèle n'est pas disponible."
        )

    try:
        # Transformer les données reçues en DataFrame
        student_df = pd.DataFrame(
            [student.model_dump()]
        )

        # Effectuer la prédiction
        prediction = int(model.predict(student_df)[0])

        return {
            "prediction": prediction,
            "result": (
                "Réussite" if prediction == 1 else "Échec"
            )
        }

    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=str(e)
        )
