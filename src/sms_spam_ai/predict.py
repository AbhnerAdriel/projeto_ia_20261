"""Predição de mensagens SMS usando o modelo treinado.

Este módulo foi pensado para dois usos:
1. uso interno pelo código, por meio da função ``predict_message``;
2. uso direto pelo terminal, por meio do comando ``python predict_message.py --text \"...\"``.

A função ``predict_message`` retorna um dicionário estruturado, útil para futuras etapas
como API/endpoint. Já o ``main`` imprime uma resposta formatada e mais fácil de ler.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from textwrap import fill

import joblib
import numpy as np


HAM_LABEL = "ham"
SPAM_LABEL = "spam"


def sigmoid(value: float) -> float:
    """Converte uma margem do modelo para uma escala aproximada entre 0 e 1.

    Observação importante: no caso do LinearSVC, esse valor não é uma probabilidade
    calibrada. Ele serve apenas como uma leitura aproximada da tendência do modelo.
    """
    return float(1 / (1 + np.exp(-value)))


def predict_message(model_path: Path, message: str) -> dict:
    """Carrega o modelo treinado e classifica uma mensagem SMS.

    Parameters
    ----------
    model_path:
        Caminho do arquivo ``.joblib`` com o pipeline treinado.
    message:
        Texto da mensagem SMS a ser classificada.

    Returns
    -------
    dict
        Dicionário com a mensagem original, a classe prevista e scores auxiliares.
    """
    if not model_path.exists():
        raise FileNotFoundError(
            f"Modelo não encontrado em: {model_path}\n"
            "Verifique se você está na pasta raiz do projeto ou treine novamente com: "
            "python train_model.py --data-path data/raw/SMSSpamCollection --output-dir ."
        )

    model = joblib.load(model_path)
    prediction = int(model.predict([message])[0])
    label = SPAM_LABEL if prediction == 1 else HAM_LABEL

    result = {
        "message": message,
        "prediction": label,
    }

    # Alguns modelos fornecem probabilidade real; outros, como LinearSVC, fornecem margem.
    if hasattr(model, "predict_proba"):
        prob_spam = float(model.predict_proba([message])[0][1])
        result["spam_probability"] = prob_spam
    elif hasattr(model, "decision_function"):
        margin = float(model.decision_function([message])[0])
        result["spam_score_margin"] = margin
        result["spam_score_sigmoid_approx"] = sigmoid(margin)

    return result


def format_prediction_output(result: dict) -> str:
    """Formata a saída da predição para leitura humana no terminal."""
    prediction = result["prediction"]
    prediction_upper = prediction.upper()

    if prediction == SPAM_LABEL:
        meaning = "mensagem suspeita/indesejada"
        conclusion = "O modelo encontrou características associadas a mensagens de spam."
    else:
        meaning = "mensagem legítima"
        conclusion = "O modelo entendeu que a mensagem parece normal, sem fortes sinais de spam."

    lines = [
        "=" * 68,
        "RESULTADO DA CLASSIFICAÇÃO",
        "=" * 68,
        "Mensagem analisada:",
        f'  "{result["message"]}"',
        "",
        f"Classificação final: {prediction_upper} ({meaning})",
    ]

    if "spam_probability" in result:
        probability = result["spam_probability"]
        lines.extend(
            [
                f"Probabilidade estimada de spam: {probability:.2%}",
                "",
                "Observação:",
                fill(
                    "Este modelo fornece uma probabilidade estimada. Mesmo assim, a decisão "
                    "final deve ser interpretada dentro do contexto do dataset usado no treinamento.",
                    width=68,
                ),
            ]
        )

    if "spam_score_margin" in result:
        margin = result["spam_score_margin"]
        sigmoid_approx = result["spam_score_sigmoid_approx"]
        lines.extend(
            [
                f"Pontuação aproximada de spam: {sigmoid_approx:.2%}",
                f"Margem interna do modelo: {margin:.4f}",
                "",
                "Como interpretar:",
                fill(
                    "Margem negativa tende para HAM. Margem positiva tende para SPAM. "
                    "Quanto mais distante de zero, mais firme tende a ser a decisão do modelo.",
                    width=68,
                ),
                "",
                "Observação:",
                fill(
                    "A pontuação aproximada de spam é uma conversão da margem para uma escala "
                    "mais fácil de ler. Como o modelo final usa LinearSVC, esse valor não deve "
                    "ser tratado como probabilidade perfeita, mas como um indicador auxiliar.",
                    width=68,
                ),
            ]
        )

    lines.extend(
        [
            "",
            "Conclusão:",
            fill(conclusion, width=68),
            "=" * 68,
        ]
    )

    return "\n".join(lines)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Classifica uma mensagem SMS como spam ou ham.")
    parser.add_argument(
        "--model-path",
        type=Path,
        default=Path("models/sms_spam_classifier.joblib"),
        help="Caminho para o modelo treinado em formato .joblib.",
    )
    parser.add_argument("--text", type=str, required=True, help="Mensagem SMS a ser classificada.")
    parser.add_argument(
        "--json",
        action="store_true",
        help="Mostra a saída técnica em formato de dicionário, útil para depuração.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    result = predict_message(args.model_path, args.text)

    if args.json:
        print(result)
    else:
        print(format_prediction_output(result))


if __name__ == "__main__":
    main()
