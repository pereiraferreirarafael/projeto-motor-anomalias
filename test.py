import requests

BASE_URL = "http://localhost:8000"

def predict(rotacao_rpm: float, vibracao_mm_s: float, temperatura_c: float, corrente_a: float) -> dict:
    """
    Envia as leituras do motor para o endpoint POST /predict.

    Retorna um dict no formato:

    {
      "falha": "Normal",
      "probabilidades": {
        "Normal": 0.97,
        "Desbalanceamento": 0.01,
        "Superaquecimento": 0.01,
        "Falha mecanica": 0.01
      }
    }
    """
    payload = {
        "rotacao_rpm": rotacao_rpm,
        "vibracao_mm_s": vibracao_mm_s,
        "temperatura_c": temperatura_c,
        "corrente_a": corrente_a,
    }

    response = requests.post(f"{BASE_URL}/predict", json=payload)
    response.raise_for_status()
    return response.json()


if __name__ == "__main__":
    exemplos = [
        # Operacao normal
        {"rotacao_rpm": 1780, "vibracao_mm_s": 2.5, "temperatura_c": 75.0, "corrente_a": 12.3},
        # Vibracao alta (possivel desbalanceamento)
        {"rotacao_rpm": 1760, "vibracao_mm_s": 9.8, "temperatura_c": 78.0, "corrente_a": 13.1},
        # Temperatura alta (possivel superaquecimento)
        {"rotacao_rpm": 1760, "vibracao_mm_s": 3.0, "temperatura_c": 110.0, "corrente_a": 15.5},
    ]

    for exemplo in exemplos:
        resultado = predict(**exemplo)
        print(f"Entrada: {exemplo}")
        print(f"Predicao: {resultado['falha']}")
        print(f"Probabilidades: {resultado['probabilidades']}\n")