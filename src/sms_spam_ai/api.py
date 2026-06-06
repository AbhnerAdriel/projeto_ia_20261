"""API FastAPI para consumir o modelo treinado de detecção de spam em SMS.

Este módulo implementa a Etapa 3 do projeto: disponibilizar um endpoint simples
que recebe uma mensagem, processa a entrada com o pipeline treinado e retorna a
previsão do modelo.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from sms_spam_ai.predict import HAM_LABEL, SPAM_LABEL, predict_message

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_MODEL_PATH = PROJECT_ROOT / "models" / "sms_spam_classifier.joblib"


def get_model_path() -> Path:
    """Retorna o caminho do modelo, permitindo sobrescrita por variável de ambiente."""
    env_model_path = os.getenv("SMS_SPAM_MODEL_PATH")
    if env_model_path:
        return Path(env_model_path).expanduser().resolve()
    return DEFAULT_MODEL_PATH


class PredictionRequest(BaseModel):
    """Corpo esperado pelo endpoint de predição."""

    message: str = Field(
        ...,
        min_length=1,
        description="Texto da mensagem SMS que será classificada como ham ou spam.",
        examples=["Congratulations! You won a free prize. Click here now."],
    )


class PredictionResponse(BaseModel):
    """Resposta retornada pela API após a classificação."""

    message: str
    prediction: str
    is_spam: bool
    label_description: str
    spam_probability: float | None = None
    spam_score_margin: float | None = None
    spam_score_sigmoid_approx: float | None = None
    model_path: str


app = FastAPI(
    title="API - Detecção de SPAM em Mensagens SMS",
    description=(
        "Endpoint simples para consumir o modelo treinado do projeto de IA. "
        "Recebe uma mensagem SMS e retorna a previsão ham ou spam."
    ),
    version="1.1.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/", tags=["status"])
def root() -> dict[str, Any]:
    """Rota inicial com informações básicas da API."""
    return {
        "project": "Detecção de SPAM em Mensagens SMS",
        "status": "online",
        "docs": "/docs",
        "predict_endpoint": "/predict",
    }


@app.get("/health", tags=["status"])
def health_check() -> dict[str, Any]:
    """Verifica se a API está ativa e se o arquivo do modelo existe."""
    model_path = get_model_path()
    return {
        "status": "ok",
        "model_found": model_path.exists(),
        "model_path": str(model_path),
    }


@app.post("/predict", response_model=PredictionResponse, tags=["prediction"])
def predict(payload: PredictionRequest) -> PredictionResponse:
    """Classifica uma mensagem SMS usando o modelo treinado.

    A entrada é recebida em JSON, o texto é validado e enviado ao pipeline salvo
    em ``models/sms_spam_classifier.joblib``. A saída retorna a classe prevista e,
    quando disponível, pontuações auxiliares para interpretação.
    """
    message = payload.message.strip()
    if not message:
        raise HTTPException(
            status_code=400,
            detail="A mensagem não pode estar vazia ou conter apenas espaços.",
        )

    model_path = get_model_path()
    try:
        result = predict_message(model_path=model_path, message=message)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except Exception as exc:  # pragma: no cover - proteção para erros inesperados em produção local
        raise HTTPException(status_code=500, detail=f"Erro ao gerar previsão: {exc}") from exc

    prediction = result["prediction"]
    label_description = (
        "Mensagem suspeita/indesejada" if prediction == SPAM_LABEL else "Mensagem legítima"
    )

    return PredictionResponse(
        message=result["message"],
        prediction=prediction,
        is_spam=prediction == SPAM_LABEL,
        label_description=label_description,
        spam_probability=result.get("spam_probability"),
        spam_score_margin=result.get("spam_score_margin"),
        spam_score_sigmoid_approx=result.get("spam_score_sigmoid_approx"),
        model_path=str(model_path),
    )
