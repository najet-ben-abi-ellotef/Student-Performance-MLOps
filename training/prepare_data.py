from pathlib import Path
import pandas as pd
from sklearn.model_selection import train_test_split


# 1. Définir les chemins du projet
BASE_DIR = Path(__file__).resolve().parent.parent

DATA_PATH = BASE_DIR / "data" / "raw" / "student-mat.csv"
OUTPUT_DIR = BASE_DIR / "data" / "processed"


# 2. Charger le dataset
def load_data():
    df = pd.read_csv(DATA_PATH, sep=";")
    return df


# 3. Préparer les variables et la cible
def prepare_data(df):

    # Réussite = 1 si G3 >= 10, sinon 0
    df = df.copy()
    df["performance"] = (df["G3"] >= 10).astype(int)

    # Supprimer les notes pour éviter la fuite de données
    X = df.drop(columns=["G1", "G2", "G3", "performance"])

    # Variable cible
    y = df["performance"]

    return X, y


# 4. Séparer les données
def split_data(X, y):

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=42,
        stratify=y
    )

    return X_train, X_test, y_train, y_test


if __name__ == "__main__":

    df = load_data()
    X, y = prepare_data(df)

    X_train, X_test, y_train, y_test = split_data(X, y)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    X_train.to_csv(OUTPUT_DIR / "X_train.csv", index=False)
    X_test.to_csv(OUTPUT_DIR / "X_test.csv", index=False)
    y_train.to_csv(OUTPUT_DIR / "y_train.csv", index=False)
    y_test.to_csv(OUTPUT_DIR / "y_test.csv", index=False)

    print("Préparation des données terminée !")
    print("Nombre d'observations :", len(df))
    print("Variables explicatives :", X.shape[1])
    print("Train :", len(X_train))
    print("Test :", len(X_test))