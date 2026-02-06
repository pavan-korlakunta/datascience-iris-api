import joblib
import pandas as pd
from fastapi import FastAPI

app = FastAPI()
model = joblib.load("artifacts/model.joblib")


@app.get("/")
def root():
    return {"status": "ok"}


@app.post("/predict")
def predict(payload: dict):
    df = pd.DataFrame([payload])
    pred = int(model.predict(df)[0])
    proba = model.predict_proba(df)[0].tolist()
    return {"predicted_class": pred, "probabilities": proba}
