"""Comparação dos modelos treinados a partir dos registros CSV.

Este módulo lê os arquivos históricos criados pelo treinamento e imprime uma
visão simples dos melhores resultados, facilitando a análise de evolução entre
execuções.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd


def format_metric(value: float | int | None) -> str:
    """Formata métricas de 0 a 1 como percentual."""
    if value is None or pd.isna(value):
        return "-"
    return f"{float(value) * 100:.2f}%"


def load_csv(path: Path) -> pd.DataFrame:
    """Carrega um CSV obrigatório de comparação."""
    if not path.exists():
        raise FileNotFoundError(
            f"Arquivo não encontrado: {path}\n"
            "Treine o modelo primeiro com: python train_model.py --data-path data/raw/SMSSpamCollection --output-dir ."
        )
    return pd.read_csv(path)


def compare_models(reports_dir: Path, top_n: int = 10) -> str:
    """Monta um relatório textual de comparação dos modelos treinados."""
    experiments_path = reports_dir / "model_experiments_registry.csv"
    runs_path = reports_dir / "model_runs_registry.csv"

    experiments = load_csv(experiments_path)
    runs = load_csv(runs_path)

    top_experiments = experiments.sort_values(
        ["f1_spam", "recall_spam", "precision_spam"], ascending=False
    ).head(top_n)
    recent_runs = runs.tail(top_n)

    lines = [
        "=" * 76,
        "COMPARAÇÃO DOS MODELOS TREINADOS",
        "=" * 76,
        "",
        "Melhores modelos avaliados no histórico:",
    ]

    for _, row in top_experiments.iterrows():
        marker = "*" if bool(row.get("is_best_model", False)) else "-"
        lines.append(
            f"{marker} run={row['run_id']} | modelo={row['model']} | "
            f"F1 spam={format_metric(row['f1_spam'])} | "
            f"recall spam={format_metric(row['recall_spam'])} | "
            f"precisão spam={format_metric(row['precision_spam'])} | "
            f"acurácia={format_metric(row['accuracy'])}"
        )

    lines.extend(["", "Melhor modelo de cada execução recente:"])
    for _, row in recent_runs.iterrows():
        lines.append(
            f"- run={row['run_id']} | data={row['generated_at']} | "
            f"melhor_modelo={row['best_model']} | "
            f"F1 spam={format_metric(row['best_f1_spam'])} | "
            f"acurácia={format_metric(row['best_accuracy'])}"
        )

    lines.extend(
        [
            "",
            "Arquivos usados nesta comparação:",
            f"- {experiments_path}",
            f"- {runs_path}",
            "=" * 76,
        ]
    )
    return "\n".join(lines)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Compara modelos treinados usando os CSVs históricos.")
    parser.add_argument(
        "--reports-dir",
        type=Path,
        default=Path("reports"),
        help="Pasta onde ficam os arquivos CSV gerados pelo treinamento.",
    )
    parser.add_argument(
        "--top-n",
        type=int,
        default=10,
        help="Quantidade de registros exibidos na comparação.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    print(compare_models(args.reports_dir, args.top_n))


if __name__ == "__main__":
    main()
