"""Funções e transformadores de pré-processamento textual.

O objetivo deste módulo é concentrar as regras de limpeza de texto para que a
mesma transformação usada no treinamento também seja usada na predição futura.
"""

from __future__ import annotations

import re
import unicodedata
from typing import Iterable, List

from sklearn.base import BaseEstimator, TransformerMixin


class TextCleaner(BaseEstimator, TransformerMixin):
    """Normaliza mensagens SMS antes da vetorização TF-IDF.

    A limpeza foi pensada para mensagens curtas e ruidosas. Em vez de remover
    todos os sinais úteis, alguns padrões comuns de spam são substituídos por
    tokens padronizados, como ``urltoken``, ``phonetoken`` e ``moneytoken``.
    Isso ajuda o modelo a generalizar melhor quando aparecem novos números,
    links ou valores monetários.
    """

    def __init__(self, lowercase: bool = True, normalize_numbers: bool = True) -> None:
        self.lowercase = lowercase
        self.normalize_numbers = normalize_numbers

    def fit(self, X: Iterable[str], y=None):  # noqa: D401
        """Mantém compatibilidade com pipelines do scikit-learn."""
        return self

    def transform(self, X: Iterable[str]) -> List[str]:
        """Aplica a limpeza em uma lista/série de textos."""
        return [self.clean_text(text) for text in X]

    def clean_text(self, text: str) -> str:
        """Limpa uma única mensagem SMS."""
        text = str(text)
        text = unicodedata.normalize("NFKC", text)

        if self.lowercase:
            text = text.lower()

        # Elementos muito comuns em mensagens fraudulentas/promocionais.
        text = re.sub(r"https?://\S+|www\.\S+", " urltoken ", text)
        text = re.sub(r"\b[\w\.-]+@[\w\.-]+\.\w+\b", " emailtoken ", text)
        text = re.sub(r"£|\$|€|rs\.?|usd|gbp", " moneytoken ", text)

        # Sequências numéricas longas frequentemente representam telefones/códigos.
        text = re.sub(r"\b\d{5,}\b", " phonetoken ", text)

        if self.normalize_numbers:
            text = re.sub(r"\b\d+\b", " numbertoken ", text)

        # Mantém letras, números, underscores e espaços; remove pontuação solta.
        text = re.sub(r"[^a-z0-9_\s]+", " ", text)
        text = re.sub(r"\s+", " ", text).strip()
        return text
