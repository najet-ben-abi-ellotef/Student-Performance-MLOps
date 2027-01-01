
from pathlib import Path
import os
import re

import pandas as pd
import mlflow
import mlflow.pyfunc

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field


# ==================================================
# 1. CONFIGURATION
# ==================================================

BASE_DIR = Path(__file__).resolve().parent.parent

MLFLOW_TRACKING_URI = os.getenv(
    "MLFLOW_TRACKING_URI",
    f"sqlite:///{(BASE_DIR / 'mlflow.db').as_posix()}"
)

mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)

MODEL_NAME = "StudentPerformanceChampion"
MODEL_ALIAS = "champion"

# Modèle champion exporté depuis MLflow
EXPORTED_MODEL_PATH = Path(
    os.getenv(
        "MODEL_PATH",
        str(BASE_DIR / "models" / "champion")
    )
)

IS_DOCKER = os.getenv("DOCKER_ENV", "false").lower() == "true"
DOCKER_ARTIFACT_ROOT = Path("/app/mlruns")

app = FastAPI(
    title="Student Performance API",
    description="API de prédiction de la réussite des étudiants",
    version="1.0.0"
)


# ==================================================
# 2. RESOLUTION DU MODELE
# ==================================================

def resolve_model_uri():

    # PRIORITE 1 : modèle champion exporté
    if EXPORTED_MODEL_PATH.is_dir():

        mlmodel_file = EXPORTED_MODEL_PATH / "MLmodel"
        model_file = EXPORTED_MODEL_PATH / "model.skops"

        if not mlmodel_file.exists() or not model_file.exists():
            raise FileNotFoundError(
                f"Le modèle exporté est incomplet : {EXPORTED_MODEL_PATH}"
            )

        print(
            f"Chargement du modèle champion exporté : "
            f"{EXPORTED_MODEL_PATH}"
        )

        return str(EXPORTED_MODEL_PATH)

    # PRIORITE 2 : registre MLflow existant
    client = mlflow.MlflowClient(
        tracking_uri=MLFLOW_TRACKING_URI
    )

    model_version = client.get_model_version_by_alias(
        MODEL_NAME,
        MODEL_ALIAS
    )

    logged_model = client.get_logged_model(
        model_version.source.split("/")[-1]
    )

    artifact_location = logged_model.artifact_location

    if IS_DOCKER:

        match = re.search(
            r"mlruns[/\\](.*)$",
            artifact_location,
            re.IGNORECASE
        )

        if not match:
            raise RuntimeError(
                f"Impossible de résoudre le chemin MLflow : "
                f"{artifact_location}"
            )

        relative_path = match.group(1).replace("\\", "/")
        artifact_path = DOCKER_ARTIFACT_ROOT / relative_path

        if not artifact_path.exists():
            raise FileNotFoundError(
                f"Artefact MLflow introuvable : {artifact_path}"
            )

        return str(artifact_path)

    return f"models:/{MODEL_NAME}@{MODEL_ALIAS}"


# ==================================================
# 3. CHARGEMENT DU MODELE CHAMPION
# ==================================================

model = None
model_error = None

try:
    model_uri = resolve_model_uri()
    model = mlflow.pyfunc.load_model(model_uri)

    print(f"Modèle champion chargé avec succès : {model_uri}")

except Exception as e:
    model_error = str(e)
    print(f"Erreur de chargement du modèle : {model_error}")


# ==================================================
# 4. STRUCTURE DES DONNEES
# ==================================================

class StudentData(BaseModel):

    school: str
    sex: str
    age: int = Field(ge=15, le=22)
    address: str
    famsize: str
    Pstatus: str

    Medu: int = Field(ge=0, le=4)
    Fedu: int = Field(ge=0, le=4)

    Mjob: str
    Fjob: str
    reason: str
    guardian: str

    traveltime: int = Field(ge=1, le=4)
    studytime: int = Field(ge=1, le=4)
    failures: int = Field(ge=0, le=4)

    schoolsup: str
    famsup: str
    paid: str
    activities: str
    nursery: str
    higher: str
    internet: str
    romantic: str

    famrel: int = Field(ge=1, le=5)
    freetime: int = Field(ge=1, le=5)
    goout: int = Field(ge=1, le=5)
    Dalc: int = Field(ge=1, le=5)
    Walc: int = Field(ge=1, le=5)
    health: int = Field(ge=1, le=5)
    absences: int = Field(ge=0)


# ==================================================
# 5. ENDPOINT HEALTH
# ==================================================

@app.get("/health")
def health():

    return {
        "status": "ok",
        "model_loaded": model is not None,
        "model_name": MODEL_NAME,
        "model_alias": MODEL_ALIAS,
        "model_error": model_error
    }


# ==================================================
# 6. ENDPOINT PREDICTION
# ==================================================

@app.post("/predict")
def predict(student: StudentData):

    if model is None:
        raise HTTPException(
            status_code=503,
            detail="Le modèle n'est pas disponible."
        )

    try:
        student_df = pd.DataFrame(
            [student.model_dump()]
        )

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
