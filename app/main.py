"""FastAPI app (work in progress).

    uvicorn app.main:app --reload

TODO: Pydantic input validation, /health, /model-info, error handling.
"""
import joblib
import pandas as pd
from fastapi import FastAPI

from src.config import MODEL_PATH

app = FastAPI(title="Insurance Premium Prediction API", version="0.1.0")
model = joblib.load(MODEL_PATH) if MODEL_PATH.exists() else None


@app.get("/")
def home():
    return {"message": "Insurance Premium Prediction API (in progress)"}


@app.post("/predict")
def predict(data: dict):
    # TODO: replace dict with a validated schema
    df = pd.DataFrame([data])
    return {"predicted_category": model.predict(df)[0]}
