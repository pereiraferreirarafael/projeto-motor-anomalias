from fastapi import FastAPI
from pydantic import BaseModel, Field
from src.functions.model import predict as model_predict

app = FastAPI(
    title="Motor Anomalias API"
)


class SensorReading(BaseModel):
    rotacao_rpm: float = Field(gt=0)
    vibracao_mm_s: float
    temperatura_c: float
    corrente_a: float


@app.post("/predict")
def predict(reading: SensorReading) -> dict[str, object]:
    return model_predict(vars=reading.dict())