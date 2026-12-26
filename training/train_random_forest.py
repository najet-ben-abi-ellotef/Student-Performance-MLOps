
from pathlib import Path

import pandas as pd
import mlflow
import mlflow.sklearn

from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report
)

from preprocessing import build_preprocessor


# ==================================================
# 1. CHEMINS
# ==================================================

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data" / "processed"

X_TRAIN_PATH = DATA_DIR / "X_train.csv"
X_TEST_PATH = DATA_DIR / "X_test.csv"
Y_TRAIN_PATH = DATA_DIR / "y_train.csv"
Y_TEST_PATH = DATA_DIR / "y_test.csv"


# ==================================================
# 2. CHARGEMENT DES DONNEES
# ==================================================

X_train = pd.read_csv(X_TRAIN_PATH)
X_test = pd.read_csv(X_TEST_PATH)

y_train = pd.read_csv(Y_TRAIN_PATH)["performance"]
y_test = pd.read_csv(Y_TEST_PATH)["performance"]


# ==================================================
# 3. CONSTRUCTION DU PIPELINE
# ==================================================

preprocessor = build_preprocessor(X_train)

model = RandomForestClassifier(
    n_estimators=200,
    random_state=42,
    n_jobs=-1
)

pipeline = Pipeline(
    steps=[
        ("preprocessor", preprocessor),
        ("classifier", model)
    ]
)


# ==================================================
# 4. CONFIGURATION MLFLOW
# ==================================================

mlflow.set_experiment("Student_Performance_Classification")


# ==================================================
# 5. ENTRAINEMENT ET SUIVI
# ==================================================

with mlflow.start_run(run_name="Random_Forest"):

    pipeline.fit(X_train, y_train)

    y_pred = pipeline.predict(X_test)

    accuracy = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred, zero_division=0)
    recall = recall_score(y_test, y_pred, zero_division=0)
    f1 = f1_score(y_test, y_pred, zero_division=0)

    # Enregistrer les paramètres
    mlflow.log_param("model", "RandomForestClassifier")
    mlflow.log_param("n_estimators", 200)
    mlflow.log_param("random_state", 42)
    mlflow.log_param("n_jobs", -1)
    mlflow.log_param("test_size", 0.20)

    # Enregistrer les métriques
    mlflow.log_metric("accuracy", accuracy)
    mlflow.log_metric("precision", precision)
    mlflow.log_metric("recall", recall)
    mlflow.log_metric("f1_score", f1)

    # Enregistrer le pipeline complet
    mlflow.sklearn.log_model(
    pipeline,
    name="random_forest_model",
    skops_trusted_types=["sklearn.tree._tree.Tree"]
)

    print("\n===== RESULTATS RANDOM FOREST =====")
    print("Accuracy :", round(accuracy, 4))
    print("Precision:", round(precision, 4))
    print("Recall   :", round(recall, 4))
    print("F1-score :", round(f1, 4))

    print("\nRapport de classification :")
    print(classification_report(y_test, y_pred, zero_division=0))

    print("\nModele Random Forest enregistre dans MLflow.")
