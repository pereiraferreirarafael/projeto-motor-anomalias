from fastapi import FastAPI
from src.functions.model import predict as model_predict
from pydantic import BaseModel

app = FastAPI(
    title="Motor Anomalias API"
)

class InputData(BaseModel):
    rotacao_rpm: float
    vibracao_mm_s: float
    temperatura_c: float
    corrente_a: float

@app.get("/health")
def health_check():
    return {"status": "ok"}

@app.post("/predict")
def predict(vars: InputData) -> dict:
    predicao = model_predict(vars=vars.model_dump())
    return predicao