"""Frontend Streamlit para interagir com o modelo de detecção de spam.

Este módulo implementa a Etapa 4 do projeto: uma interface web simples para o
usuário digitar uma mensagem SMS e visualizar a previsão do modelo. Por padrão,
a interface tenta consumir o endpoint FastAPI em http://127.0.0.1:8000/predict.
Caso a API não esteja em execução, é possível usar o modelo local como fallback.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import requests
import streamlit as st

from sms_spam_ai.predict import SPAM_LABEL, predict_message

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_MODEL_PATH = PROJECT_ROOT / "models" / "sms_spam_classifier.joblib"
DEFAULT_API_URL = os.getenv("SMS_SPAM_API_URL", "http://127.0.0.1:8000/predict")


def predict_with_api(message: str, api_url: str) -> dict[str, Any]:
    """Envia a mensagem para o endpoint FastAPI e retorna a resposta em JSON."""
    response = requests.post(api_url, json={"message": message}, timeout=10)
    response.raise_for_status()
    result = response.json()
    result["prediction_source"] = "Endpoint FastAPI"
    return result


def predict_locally(message: str) -> dict[str, Any]:
    """Executa a predição diretamente pelo modelo local salvo em disco."""
    result = predict_message(model_path=DEFAULT_MODEL_PATH, message=message)
    result["is_spam"] = result["prediction"] == SPAM_LABEL
    result["label_description"] = (
        "Mensagem suspeita/indesejada" if result["is_spam"] else "Mensagem legítima"
    )
    result["model_path"] = str(DEFAULT_MODEL_PATH)
    result["prediction_source"] = "Modelo local"
    return result


def show_prediction(result: dict[str, Any]) -> None:
    """Renderiza o resultado da classificação na tela."""
    prediction = result["prediction"]
    is_spam = result.get("is_spam", prediction == SPAM_LABEL)

    st.subheader("Resultado da previsão")
    if is_spam:
        st.error("A mensagem foi classificada como SPAM.")
    else:
        st.success("A mensagem foi classificada como HAM, ou seja, parece legítima.")

    st.write(f"**Classe prevista:** `{prediction}`")
    st.write(f"**Interpretação:** {result.get('label_description', 'Sem descrição disponível')}")
    st.write(f"**Origem da previsão:** {result.get('prediction_source', 'Não informado')}")

    if result.get("spam_probability") is not None:
        spam_probability = float(result["spam_probability"])
        st.metric("Probabilidade estimada de spam", f"{spam_probability:.2%}")
        st.progress(min(max(spam_probability, 0.0), 1.0))

    elif result.get("spam_score_sigmoid_approx") is not None:
        spam_score = float(result["spam_score_sigmoid_approx"])
        st.metric("Pontuação aproximada de spam", f"{spam_score:.2%}")
        st.progress(min(max(spam_score, 0.0), 1.0))
        st.caption(
            "Essa pontuação é uma aproximação gerada a partir da margem interna do modelo. "
            "Ela ajuda na leitura do resultado, mas não deve ser tratada como probabilidade perfeita."
        )

    with st.expander("Ver resposta técnica"):
        st.json(result)


def main() -> None:
    """Executa a aplicação Streamlit."""
    st.set_page_config(
        page_title="Detector de SPAM SMS",
        page_icon="📩",
        layout="centered",
    )

    st.title("📩 Detector de SPAM em Mensagens SMS")
    st.write(
        "Digite uma mensagem abaixo para o modelo classificar como `ham` "
        "(mensagem legítima) ou `spam` (mensagem indesejada/suspeita)."
    )

    with st.sidebar:
        st.header("Configuração")
        api_url = st.text_input("URL do endpoint FastAPI", value=DEFAULT_API_URL)
        use_api = st.checkbox("Usar endpoint FastAPI", value=True)
        allow_local_fallback = st.checkbox(
            "Usar modelo local se a API não responder",
            value=True,
            help="Mantém o frontend funcionando mesmo quando o servidor FastAPI não estiver aberto.",
        )
        st.caption("Para usar o endpoint, rode antes: `python run_api.py`.")

    example_message = "Congratulations! You won a free prize. Click here now."
    message = st.text_area(
        "Mensagem SMS",
        value="",
        placeholder=example_message,
        height=150,
    )

    col1, col2 = st.columns(2)
    with col1:
        analyze = st.button("Classificar mensagem", type="primary", use_container_width=True)
    with col2:
        load_example = st.button("Usar exemplo de SPAM", use_container_width=True)

    if load_example:
        message = example_message
        st.info(f"Exemplo carregado: {example_message}")

    if analyze or load_example:
        clean_message = message.strip()
        if not clean_message:
            st.warning("Digite uma mensagem antes de solicitar a classificação.")
            return

        try:
            if use_api:
                result = predict_with_api(clean_message, api_url)
            else:
                result = predict_locally(clean_message)
        except requests.RequestException as exc:
            if not allow_local_fallback:
                st.error(f"Não foi possível consumir o endpoint FastAPI: {exc}")
                st.stop()

            st.warning(
                "Não foi possível acessar o endpoint FastAPI. "
                "A previsão abaixo foi feita usando o modelo local salvo no projeto."
            )
            result = predict_locally(clean_message)
        except Exception as exc:  # pragma: no cover - feedback amigável no frontend
            st.error(f"Não foi possível gerar a previsão: {exc}")
            st.stop()

        show_prediction(result)


if __name__ == "__main__":
    main()
