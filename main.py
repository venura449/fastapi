from fastapi import FastAPI
from pydantic import BaseModel
import pandas as pd
import joblib

app = FastAPI()

model = joblib.load("breast_risk_model.joblib")

prediction_vars = [
    'Family_History',
    'BMI',
    'HRT_Usage',
    'Estrogen_Cosmetics',
    'No_or_Late_Pregnancy',
    'Late_Menopause',
    'Alcohol'
]

class RiskInput(BaseModel):
    Family_History: int
    BMI: float
    HRT_Usage: int
    Estrogen_Cosmetics: int
    No_or_Late_Pregnancy: int
    Late_Menopause: int
    Alcohol: int

@app.get("/")
def root():
    return {"status": "ok"}

@app.post("/predict")
def predict(data: RiskInput):
    df = pd.DataFrame([data.dict()])
    df = df[prediction_vars]

    pred = model.predict(df)[0]

    label_map = {
        0: "Low",
        1: "Moderate",
        2: "High"
    }

    return {
        "prediction": int(pred),
        "label": label_map[int(pred)]
    }