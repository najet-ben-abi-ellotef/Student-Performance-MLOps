
import mlflow
from mlflow import MlflowClient

# Nom du modèle enregistré dans MLflow
MODEL_NAME = "StudentPerformanceChampion"

# Récupérer le dernier run Logistic Regression réussi
experiment = mlflow.get_experiment_by_name(
    "Student_Performance_Classification"
)

if experiment is None:
    raise Exception("Experiment introuvable")

runs = mlflow.search_runs(
    experiment_ids=[experiment.experiment_id],
    filter_string="attributes.status = 'FINISHED' and attributes.run_name = 'Logistic_Regression'",
    order_by=["attributes.start_time DESC"]
)

if runs.empty:
    raise Exception("Aucun run Logistic Regression réussi")

run_id = runs.iloc[0]["run_id"]

# Enregistrer le modèle dans le Model Registry
model_uri = f"runs:/{run_id}/logistic_regression_model"

result = mlflow.register_model(
    model_uri=model_uri,
    name=MODEL_NAME
)

print("Modèle enregistré dans le Model Registry !")
print("Nom :", result.name)
print("Version :", result.version)

# Définir l'alias champion
client = MlflowClient()

client.set_registered_model_alias(
    name=MODEL_NAME,
    alias="champion",
    version=result.version
)

print("Alias champion attribué avec succès !")
