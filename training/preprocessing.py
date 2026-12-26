from pathlib import Path
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.pipeline import Pipeline


# Colonnes à traiter
NUMERIC_FEATURES = [
    "age", "Medu", "Fedu", "traveltime", "studytime",
    "failures", "famrel", "freetime", "goout",
    "Dalc", "Walc", "health", "absences"
]

# Toutes les autres colonnes seront catégorielles.
# Cette liste sera déterminée automatiquement à partir de X_train.


def build_preprocessor(X_train):
    """
    Construit le préprocesseur à partir des colonnes de X_train.
    """

    numeric_features = [
        col for col in NUMERIC_FEATURES if col in X_train.columns
    ]

    categorical_features = [
        col for col in X_train.columns if col not in numeric_features
    ]

    numeric_transformer = Pipeline(
        steps=[
            ("scaler", StandardScaler())
        ]
    )

    categorical_transformer = Pipeline(
        steps=[
            ("onehot", OneHotEncoder(handle_unknown="ignore"))
        ]
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, numeric_features),
            ("cat", categorical_transformer, categorical_features)
        ]
    )

    return preprocessor


if __name__ == "__main__":

    BASE_DIR = Path(__file__).resolve().parent.parent
    DATA_DIR = BASE_DIR / "data" / "processed"

    X_train = pd.read_csv(DATA_DIR / "X_train.csv")
    X_test = pd.read_csv(DATA_DIR / "X_test.csv")

    preprocessor = build_preprocessor(X_train)

    # Apprendre les transformations uniquement sur train
    X_train_processed = preprocessor.fit_transform(X_train)

    # Appliquer les mêmes transformations sur test
    X_test_processed = preprocessor.transform(X_test)

    print("Prétraitement terminé !")
    print("Dimensions X_train :", X_train_processed.shape)
    print("Dimensions X_test :", X_test_processed.shape)
    print("Nombre de variables avant :", X_train.shape[1])
    print("Nombre de variables après :", X_train_processed.shape[1])