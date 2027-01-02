"""Entraine le meme modele que training/train_mlflow.py, sans serveur MLflow."""
from pathlib import Path

import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "api" / "model" / "student_grade_model.joblib"


def main():
    df = pd.read_csv(ROOT / "data" / "student-mat.csv", sep=";")
    X = df.drop(columns=["G1", "G2", "G3"])
    y = df["G3"]
    X_train, _, y_train, _ = train_test_split(X, y, test_size=0.2, random_state=42)

    numerical = X.select_dtypes(include="number").columns
    categorical = X.columns.difference(numerical, sort=False)
    preprocessor = ColumnTransformer([
        ("num", SimpleImputer(strategy="median"), numerical),
        ("cat", Pipeline([
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore")),
        ]), categorical),
    ])
    model = Pipeline([
        ("preprocessor", preprocessor),
        ("model", RandomForestRegressor(n_estimators=100, max_depth=10, random_state=42)),
    ])
    model.fit(X_train, y_train)
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, OUTPUT)
    print(f"Modele enregistre : {OUTPUT}")


if __name__ == "__main__":
    main()
