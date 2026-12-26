
from pathlib import Path

import mlflow
import pandas as pd


# 1. Chemin de la base MLflow
BASE_DIR = Path(__file__).resolve().parent.parent
mlflow.set_tracking_uri(
    f"sqlite:///{(BASE_DIR / 'mlflow.db').as_posix()}"
)

# 2. Récupérer l'expérience
experiment_name = "Student_Performance_Classification"
experiment = mlflow.get_experiment_by_name(experiment_name)

if experiment is None:
    raise ValueError(f"Expérience introuvable : {experiment_name}")

# 3. Récupérer uniquement les runs réussis
runs = mlflow.search_runs(
    experiment_ids=[experiment.experiment_id],
    filter_string="attributes.status = 'FINISHED'",
    order_by=["attributes.start_time DESC"]
)

if runs.empty:
    raise ValueError("Aucun run réussi trouvé dans MLflow.")

# 4. Garder les deux modèles à comparer
model_names = ["Logistic_Regression", "Random_Forest"]

runs = runs[
    runs["tags.mlflow.runName"].isin(model_names)
].copy()

# Garder le run le plus récent de chaque modèle
runs = runs.drop_duplicates(
    subset=["tags.mlflow.runName"],
    keep="first"
)

# 5. Construire le tableau comparatif
comparison = pd.DataFrame({
    "Modèle": runs["tags.mlflow.runName"],
    "Accuracy": runs["metrics.accuracy"],
    "Precision": runs["metrics.precision"],
    "Recall": runs["metrics.recall"],
    "F1-score": runs["metrics.f1_score"]
})

comparison = comparison.sort_values(
    by="F1-score",
    ascending=False
)

print("\n========== COMPARAISON DES MODÈLES ==========\n")
print(comparison.to_string(index=False))

# 6. Identifier le meilleur modèle selon le F1-score
best_model = comparison.iloc[0]

print("\n========== MODÈLE RETENU SELON LE F1-SCORE ==========")
print(f"Modèle : {best_model['Modèle']}")
print(f"F1-score : {best_model['F1-score']:.4f}")

# 7. Sauvegarder les résultats
output_dir = BASE_DIR / "data" / "processed"
output_dir.mkdir(parents=True, exist_ok=True)

output_file = output_dir / "model_comparison.csv"
comparison.to_csv(output_file, index=False)

print(f"\nRésultats sauvegardés dans : {output_file}")
