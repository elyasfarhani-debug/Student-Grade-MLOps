import os
from functools import lru_cache
from pathlib import Path
from typing import Literal

import joblib
import mlflow
import mlflow.sklearn
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

app = FastAPI(title="Student Grade API")
LOCAL_MODEL = Path(__file__).parent / "model" / "student_grade_model.joblib"
YesNo = Literal["yes", "no"]
Job = Literal["teacher", "health", "services", "at_home", "other"]


class Student(BaseModel):
    school: Literal["GP", "MS"]
    sex: Literal["F", "M"]
    age: int = Field(ge=15, le=22)
    address: Literal["U", "R"]
    famsize: Literal["LE3", "GT3"]
    Pstatus: Literal["T", "A"]
    Medu: int = Field(ge=0, le=4)
    Fedu: int = Field(ge=0, le=4)
    Mjob: Job
    Fjob: Job
    reason: Literal["home", "reputation", "course", "other"]
    guardian: Literal["mother", "father", "other"]
    traveltime: int = Field(ge=1, le=4)
    studytime: int = Field(ge=1, le=4)
    failures: int = Field(ge=0, le=4)
    schoolsup: YesNo
    famsup: YesNo
    paid: YesNo
    activities: YesNo
    nursery: YesNo
    higher: YesNo
    internet: YesNo
    romantic: YesNo
    famrel: int = Field(ge=1, le=5)
    freetime: int = Field(ge=1, le=5)
    goout: int = Field(ge=1, le=5)
    Dalc: int = Field(ge=1, le=5)
    Walc: int = Field(ge=1, le=5)
    health: int = Field(ge=1, le=5)
    absences: int = Field(ge=0, le=93)


@lru_cache
def get_model():
    """Charge le modele une seule fois : Registry si MODEL_URI, sinon fichier local."""
    uri = os.getenv("MODEL_URI")
    if uri:
        mlflow.set_tracking_uri(os.getenv("MLFLOW_TRACKING_URI"))
        return mlflow.sklearn.load_model(uri)
    return joblib.load(LOCAL_MODEL)


def load_or_503():
    try:
        return get_model()
    except Exception as error:
        raise HTTPException(503, f"Modele indisponible : {error}")


@app.get("/health")
def health():
    load_or_503()
    return {"status": "ok", "model_loaded": True}


@app.post("/predict")
def predict(student: Student):
    model = load_or_503()
    grade = float(model.predict(pd.DataFrame([student.model_dump()]))[0])
    return {
        "predicted_final_grade": round(min(max(grade, 0), 20), 2),
        "scale": "0-20",
        "target": "G3",
    }
