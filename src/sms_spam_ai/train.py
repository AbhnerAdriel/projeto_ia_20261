"""Treinamento, avaliação, registro e geração de relatório do classificador SMS Spam.

Este módulo executa a etapa de treinamento do projeto de Inteligência Artificial.
O fluxo principal é:
1. carregar o dataset SMS Spam Collection;
2. remover duplicatas exatas, quando configurado;
3. dividir os dados em treino e teste de forma estratificada;
4. limpar os textos e transformá-los com TF-IDF;
5. treinar e comparar modelos clássicos de classificação;
6. escolher o melhor modelo pelo F1-score da classe spam;
7. salvar o modelo final em ``models/sms_spam_classifier.joblib``;
8. registrar métricas e histórico em CSV;
9. gerar automaticamente ``reports/treinamento_modelo.pdf`` com análises e registros.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from textwrap import wrap
from typing import Dict, Tuple

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.platypus import Image, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle
from sklearn.base import ClassifierMixin
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    average_precision_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import ComplementNB, MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

from sms_spam_ai.preprocessing import TextCleaner


RANDOM_STATE = 42
POSITIVE_LABEL = 1  # 1 = spam; 0 = ham
PROJECT_NAME = "Projeto IA - Detecção de SPAM em Mensagens"
STAGE_NAME = "Treinamento do modelo"


@dataclass(frozen=True)
class TrainingConfig:
    """Configuração principal do experimento."""

    test_size: float = 0.20
    random_state: int = RANDOM_STATE
    max_features: int = 10_000
    ngram_min: int = 1
    ngram_max: int = 2
    min_df: int = 1
    sublinear_tf: bool = True
    drop_exact_duplicates: bool = True


def load_dataset(data_path: Path) -> pd.DataFrame:
    """Carrega o arquivo SMSSpamCollection com as colunas label e message."""
    if not data_path.exists():
        raise FileNotFoundError(
            f"Dataset não encontrado em: {data_path}\n"
            "Verifique se você está na pasta raiz do projeto e se o arquivo "
            "data/raw/SMSSpamCollection existe."
        )

    df = pd.read_csv(
        data_path,
        sep="\t",
        names=["label", "message"],
        encoding="latin-1",
        quoting=3,
    )

    expected_labels = {"ham", "spam"}
    found_labels = set(df["label"].unique())
    if found_labels != expected_labels:
        raise ValueError(f"Labels inesperadas no dataset: {found_labels}")

    df["target"] = (df["label"] == "spam").astype(int)
    return df


def build_models() -> Dict[str, ClassifierMixin]:
    """Define os modelos candidatos do experimento.

    Todos são adequados para classificação textual com TF-IDF. Naive Bayes é um
    baseline forte para texto. Regressão Logística e SVM linear são modelos
    discriminativos robustos para espaços vetoriais esparsos.
    """
    return {
        "MultinomialNB": MultinomialNB(alpha=0.1),
        "ComplementNB": ComplementNB(alpha=0.1),
        "LogisticRegression": LogisticRegression(
            C=4.0,
            solver="saga",
            max_iter=500,
            random_state=RANDOM_STATE,
        ),
        "LinearSVC_balanced": LinearSVC(
            C=0.5,
            class_weight="balanced",
            dual=True,
            max_iter=5_000,
            random_state=RANDOM_STATE,
        ),
    }


def get_continuous_scores(model: ClassifierMixin, X_test) -> np.ndarray | None:
    """Retorna score contínuo para AUC/average precision quando disponível."""
    if hasattr(model, "predict_proba"):
        return model.predict_proba(X_test)[:, 1]
    if hasattr(model, "decision_function"):
        return model.decision_function(X_test)
    return None


def evaluate_model(name: str, model: ClassifierMixin, X_test, y_test) -> dict:
    """Calcula métricas do modelo no conjunto de teste."""
    y_pred = model.predict(X_test)
    cm = confusion_matrix(y_test, y_pred, labels=[0, 1])

    metrics = {
        "model": name,
        "accuracy": accuracy_score(y_test, y_pred),
        "precision_spam": precision_score(y_test, y_pred, pos_label=POSITIVE_LABEL, zero_division=0),
        "recall_spam": recall_score(y_test, y_pred, pos_label=POSITIVE_LABEL, zero_division=0),
        "f1_spam": f1_score(y_test, y_pred, pos_label=POSITIVE_LABEL, zero_division=0),
        "confusion_matrix": cm.tolist(),
        "classification_report": classification_report(
            y_test,
            y_pred,
            target_names=["ham", "spam"],
            output_dict=True,
            zero_division=0,
        ),
    }

    scores = get_continuous_scores(model, X_test)
    if scores is not None:
        metrics["roc_auc"] = roc_auc_score(y_test, scores)
        metrics["average_precision"] = average_precision_score(y_test, scores)

    return metrics


def choose_best_model(results: list[dict]) -> str:
    """Escolhe o melhor modelo priorizando F1 da classe spam e depois recall."""
    sorted_results = sorted(
        results,
        key=lambda row: (
            row["f1_spam"],
            row["recall_spam"],
            row.get("average_precision", 0.0),
        ),
        reverse=True,
    )
    return sorted_results[0]["model"]


def save_plots(results_df: pd.DataFrame, best_name: str, best_model, X_test, y_test, figures_dir: Path) -> None:
    """Salva gráficos de comparação e matriz de confusão."""
    figures_dir.mkdir(parents=True, exist_ok=True)

    metric_cols = ["accuracy", "precision_spam", "recall_spam", "f1_spam"]
    ax = results_df.set_index("model")[metric_cols].plot(kind="bar", figsize=(11, 6), rot=25)
    ax.set_title("Comparação dos modelos no conjunto de teste")
    ax.set_ylabel("Valor da métrica")
    ax.set_ylim(0, 1.05)
    ax.legend(loc="lower right")
    plt.tight_layout()
    plt.savefig(figures_dir / "metrics_comparison.png", dpi=180)
    plt.close()

    y_pred = best_model.predict(X_test)
    disp = ConfusionMatrixDisplay.from_predictions(
        y_test,
        y_pred,
        display_labels=["ham", "spam"],
        values_format="d",
    )
    disp.ax_.set_title(f"Matriz de confusão - {best_name}")
    plt.tight_layout()
    plt.savefig(figures_dir / "confusion_matrix_best_model.png", dpi=180)
    plt.close()


def append_csv(csv_path: Path, new_rows: pd.DataFrame) -> pd.DataFrame:
    """Acrescenta linhas em um CSV histórico e retorna o arquivo consolidado."""
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    if csv_path.exists():
        previous_rows = pd.read_csv(csv_path)
        combined = pd.concat([previous_rows, new_rows], ignore_index=True)
    else:
        combined = new_rows.copy()
    combined.to_csv(csv_path, index=False)
    return combined


def build_registry_rows(
    results_df: pd.DataFrame,
    run_id: str,
    generated_at: str,
    best_name: str,
    metadata: dict,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Monta DataFrames de registro histórico para comparação entre execuções."""
    experiments_df = results_df.copy()
    experiments_df.insert(0, "run_id", run_id)
    experiments_df.insert(1, "generated_at", generated_at)
    experiments_df["is_best_model"] = experiments_df["model"] == best_name
    experiments_df["train_size"] = metadata["dataset"]["train_size"]
    experiments_df["test_size"] = metadata["dataset"]["test_size"]
    experiments_df["modeling_rows"] = metadata["dataset"]["modeling_rows"]

    best_row = experiments_df.loc[experiments_df["is_best_model"]].iloc[0]
    runs_df = pd.DataFrame(
        [
            {
                "run_id": run_id,
                "generated_at": generated_at,
                "best_model": best_name,
                "best_accuracy": best_row["accuracy"],
                "best_precision_spam": best_row["precision_spam"],
                "best_recall_spam": best_row["recall_spam"],
                "best_f1_spam": best_row["f1_spam"],
                "best_roc_auc": best_row.get("roc_auc"),
                "best_average_precision": best_row.get("average_precision"),
                "train_size": metadata["dataset"]["train_size"],
                "test_size": metadata["dataset"]["test_size"],
                "modeling_rows": metadata["dataset"]["modeling_rows"],
                "model_path": metadata["model_path"],
                "report_path": str(Path("reports") / "treinamento_modelo.pdf"),
            }
        ]
    )
    return experiments_df, runs_df


def percent(value: float | int | None) -> str:
    """Formata um número como percentual."""
    if value is None or pd.isna(value):
        return "-"
    return f"{float(value) * 100:.2f}%"


def paragraph(text: str, style: ParagraphStyle) -> Paragraph:
    """Cria um parágrafo compatível com o ReportLab."""
    return Paragraph(str(text).replace("\n", "<br/>"), style)


def pdf_table(data: list[list], header: bool = True, col_widths: list[float] | None = None) -> Table:
    """Cria uma tabela PDF com estilo padrão do relatório."""
    table = Table(data, repeatRows=1 if header else 0, colWidths=col_widths)
    style_commands = [
        ("GRID", (0, 0), (-1, -1), 0.35, colors.HexColor("#B8C2CC")),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("LEFTPADDING", (0, 0), (-1, -1), 6),
        ("RIGHTPADDING", (0, 0), (-1, -1), 6),
        ("TOPPADDING", (0, 0), (-1, -1), 5),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
        ("FONTSIZE", (0, 0), (-1, -1), 8),
    ]
    if header:
        style_commands.extend(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#222A59")),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("ALIGN", (1, 1), (-1, -1), "CENTER"),
            ]
        )
    table.setStyle(TableStyle(style_commands))
    return table


def generate_training_pdf(
    pdf_path: Path,
    metadata: dict,
    results_df: pd.DataFrame,
    confusion_df: pd.DataFrame,
    experiments_history: pd.DataFrame,
    runs_history: pd.DataFrame,
    figures_dir: Path,
) -> None:
    """Gera o relatório PDF automático com análises e registros do treinamento."""
    pdf_path.parent.mkdir(parents=True, exist_ok=True)

    doc = SimpleDocTemplate(
        str(pdf_path),
        pagesize=A4,
        rightMargin=1.6 * cm,
        leftMargin=1.6 * cm,
        topMargin=1.5 * cm,
        bottomMargin=1.5 * cm,
    )

    base_styles = getSampleStyleSheet()
    title_style = ParagraphStyle(
        "CustomTitle",
        parent=base_styles["Title"],
        fontName="Helvetica-Bold",
        fontSize=18,
        leading=22,
        textColor=colors.HexColor("#222A59"),
        alignment=TA_CENTER,
        spaceAfter=12,
    )
    h2_style = ParagraphStyle(
        "SectionHeading",
        parent=base_styles["Heading2"],
        fontName="Helvetica-Bold",
        fontSize=12,
        leading=15,
        textColor=colors.HexColor("#222A59"),
        spaceBefore=10,
        spaceAfter=6,
    )
    normal_style = ParagraphStyle(
        "BodyTextCustom",
        parent=base_styles["BodyText"],
        fontName="Helvetica",
        fontSize=9,
        leading=12,
        alignment=TA_JUSTIFY,
        spaceAfter=6,
    )
    small_style = ParagraphStyle(
        "SmallTextCustom",
        parent=base_styles["BodyText"],
        fontName="Helvetica",
        fontSize=8,
        leading=10,
        spaceAfter=4,
    )

    story = []
    story.append(paragraph("Relatório de Treinamento do Modelo", title_style))
    story.append(paragraph(PROJECT_NAME, normal_style))

    summary_data = [
        ["Campo", "Registro"],
        ["Etapa", metadata["stage"]],
        ["ID da execução", metadata["run_id"]],
        ["Gerado em", metadata["generated_at"]],
        ["Dataset", "SMS Spam Collection"],
        ["Modelo salvo em", metadata["model_path"]],
        ["Melhor modelo", metadata["best_model"]],
    ]
    story.append(pdf_table(summary_data, col_widths=[4.2 * cm, 12.0 * cm]))

    story.append(paragraph("1. Fluxo implementado", h2_style))
    story.append(
        paragraph(
            "A cada novo treinamento, o projeto treina os modelos candidatos, salva o "
            "melhor modelo em models/sms_spam_classifier.joblib, registra métricas em "
            "arquivos CSV para análise e comparação histórica e gera este PDF com os "
            "principais resultados da execução.",
            normal_style,
        )
    )

    ds = metadata["dataset"]
    dataset_table = [
        ["Indicador", "Valor"],
        ["Linhas originais", ds["original_rows"]],
        ["Distribuição original", f"ham={ds['original_distribution'].get('ham', 0)}; spam={ds['original_distribution'].get('spam', 0)}"],
        ["Duplicatas exatas removidas", ds["exact_duplicates_removed"]],
        ["Linhas usadas na modelagem", ds["modeling_rows"]],
        ["Divisão treino/teste", f"treino={ds['train_size']}; teste={ds['test_size']}"],
        ["Spam no treino/teste", f"treino={ds['train_spam']}; teste={ds['test_spam']}"],
    ]
    story.append(paragraph("2. Registro do dataset utilizado", h2_style))
    story.append(pdf_table(dataset_table, col_widths=[6.0 * cm, 10.2 * cm]))

    story.append(paragraph("3. Comparação dos modelos na execução atual", h2_style))
    metrics_data = [["Modelo", "Acurácia", "Precisão spam", "Recall spam", "F1 spam", "AUC"]]
    for _, row in results_df.iterrows():
        metrics_data.append(
            [
                row["model"],
                percent(row["accuracy"]),
                percent(row["precision_spam"]),
                percent(row["recall_spam"]),
                percent(row["f1_spam"]),
                percent(row.get("roc_auc")),
            ]
        )
    story.append(pdf_table(metrics_data, col_widths=[4.5 * cm, 2.3 * cm, 2.6 * cm, 2.4 * cm, 2.2 * cm, 2.0 * cm]))

    best = metadata["best_model_metrics"]
    story.append(paragraph("4. Análise do melhor modelo", h2_style))
    story.append(
        paragraph(
            f"O melhor modelo selecionado foi {metadata['best_model']}. A seleção prioriza "
            f"o F1-score da classe spam, pois o problema é desbalanceado e a classe spam é "
            f"a mais crítica para a aplicação. Nesta execução, o melhor modelo obteve "
            f"acurácia de {percent(best.get('accuracy'))}, precisão para spam de "
            f"{percent(best.get('precision_spam'))}, recall para spam de "
            f"{percent(best.get('recall_spam'))} e F1-score para spam de "
            f"{percent(best.get('f1_spam'))}.",
            normal_style,
        )
    )

    cm_data = [["", "Predito ham", "Predito spam"]]
    for idx, row in confusion_df.iterrows():
        cm_data.append([idx, int(row["pred_ham"]), int(row["pred_spam"])])
    story.append(pdf_table(cm_data, col_widths=[4.2 * cm, 4.0 * cm, 4.0 * cm]))

    metrics_plot = figures_dir / "metrics_comparison.png"
    cm_plot = figures_dir / "confusion_matrix_best_model.png"
    if metrics_plot.exists():
        story.append(Spacer(1, 0.25 * cm))
        story.append(Image(str(metrics_plot), width=16.0 * cm, height=8.7 * cm))
    if cm_plot.exists():
        story.append(Spacer(1, 0.25 * cm))
        story.append(Image(str(cm_plot), width=12.0 * cm, height=8.6 * cm))

    story.append(paragraph("5. Registros CSV gerados para análise", h2_style))
    csv_rows = [
        ["Arquivo", "Finalidade"],
        ["reports/metrics_summary.csv", "Comparação dos modelos treinados na execução atual."],
        ["reports/model_experiments_registry.csv", "Histórico acumulado com uma linha para cada modelo avaliado em cada execução."],
        ["reports/model_runs_registry.csv", "Histórico acumulado com o melhor modelo de cada execução."],
        ["reports/confusion_matrix_best_model.csv", "Matriz de confusão do melhor modelo da execução atual."],
        ["reports/classification_report_best_model.csv", "Precisão, recall e F1-score por classe do melhor modelo."],
    ]
    story.append(pdf_table(csv_rows, col_widths=[6.2 * cm, 10.0 * cm]))

    if not runs_history.empty:
        story.append(paragraph("6. Comparação histórica das execuções", h2_style))
        recent_runs = runs_history.tail(8).copy()
        history_data = [["Execução", "Data", "Melhor modelo", "Acurácia", "F1 spam"]]
        for _, row in recent_runs.iterrows():
            history_data.append(
                [
                    row["run_id"],
                    row["generated_at"],
                    row["best_model"],
                    percent(row["best_accuracy"]),
                    percent(row["best_f1_spam"]),
                ]
            )
        story.append(pdf_table(history_data, col_widths=[3.2 * cm, 4.2 * cm, 4.2 * cm, 2.4 * cm, 2.2 * cm]))

    story.append(paragraph("7. Comentário técnico final", h2_style))
    story.append(
        paragraph(
            "O arquivo .joblib é o artefato executável usado nas predições. Os CSVs não "
            "substituem o modelo treinado; eles funcionam como registros de desempenho, "
            "rastreabilidade e comparação entre execuções. Assim, o projeto mantém uma "
            "separação adequada entre o modelo operacional e os documentos de análise.",
            normal_style,
        )
    )

    story.append(paragraph("Observação sobre idioma", h2_style))
    story.append(
        paragraph(
            "Como o dataset SMS Spam Collection é composto por mensagens em inglês, o "
            "modelo tende a ser mais confiável para mensagens nesse idioma. Ele aceita "
            "textos em português, mas a interpretação pode ser menos segura por causa do "
            "vocabulário aprendido durante o treinamento.",
            normal_style,
        )
    )

    doc.build(story)


def save_reports_and_registries(
    reports_dir: Path,
    figures_dir: Path,
    results: list[dict],
    results_df: pd.DataFrame,
    metadata: dict,
    best_name: str,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Salva arquivos de relatório atuais e históricos."""
    results_df.to_csv(reports_dir / "metrics_summary.csv", index=False)

    best_metrics = next(row for row in results if row["model"] == best_name)
    confusion_df = pd.DataFrame(
        best_metrics["confusion_matrix"],
        index=["real_ham", "real_spam"],
        columns=["pred_ham", "pred_spam"],
    )
    confusion_df.to_csv(reports_dir / "confusion_matrix_best_model.csv")

    classification_report_df = pd.DataFrame(best_metrics["classification_report"]).T
    classification_report_df.to_csv(reports_dir / "classification_report_best_model.csv")

    with open(reports_dir / "classification_report_best_model.json", "w", encoding="utf-8") as file:
        json.dump(best_metrics["classification_report"], file, indent=2, ensure_ascii=False)

    with open(reports_dir / "training_metadata.json", "w", encoding="utf-8") as file:
        json.dump(metadata, file, indent=2, ensure_ascii=False)

    experiments_df, runs_df = build_registry_rows(
        results_df=results_df,
        run_id=metadata["run_id"],
        generated_at=metadata["generated_at"],
        best_name=best_name,
        metadata=metadata,
    )
    experiments_history = append_csv(reports_dir / "model_experiments_registry.csv", experiments_df)
    runs_history = append_csv(reports_dir / "model_runs_registry.csv", runs_df)

    generate_training_pdf(
        pdf_path=reports_dir / "treinamento_modelo.pdf",
        metadata=metadata,
        results_df=results_df,
        confusion_df=confusion_df,
        experiments_history=experiments_history,
        runs_history=runs_history,
        figures_dir=figures_dir,
    )

    return experiments_history, runs_history


def run_training(data_path: Path, output_dir: Path, config: TrainingConfig) -> Tuple[dict, pd.DataFrame]:
    """Executa o treinamento completo e retorna metadados e tabela de resultados."""
    generated_at = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    run_id = datetime.now().strftime("%Y%m%d_%H%M%S")

    reports_dir = output_dir / "reports"
    figures_dir = reports_dir / "figures"
    models_dir = output_dir / "models"
    reports_dir.mkdir(parents=True, exist_ok=True)
    models_dir.mkdir(parents=True, exist_ok=True)

    # Garante que a versão Markdown antiga não continue aparecendo no projeto.
    old_markdown_report = reports_dir / "treinamento_modelo.md"
    if old_markdown_report.exists():
        old_markdown_report.unlink()

    df_raw = load_dataset(data_path)
    original_shape = df_raw.shape
    original_distribution = df_raw["label"].value_counts().to_dict()
    duplicated_count = int(df_raw.duplicated(["label", "message"]).sum())

    if config.drop_exact_duplicates:
        df = df_raw.drop_duplicates(["label", "message"]).reset_index(drop=True)
    else:
        df = df_raw.copy()

    cleaned_shape = df.shape
    cleaned_distribution = df["label"].value_counts().to_dict()

    X_train, X_test, y_train, y_test = train_test_split(
        df["message"],
        df["target"],
        test_size=config.test_size,
        stratify=df["target"],
        random_state=config.random_state,
    )

    cleaner = TextCleaner()
    X_train_clean = cleaner.transform(X_train)
    X_test_clean = cleaner.transform(X_test)

    vectorizer = TfidfVectorizer(
        strip_accents="unicode",
        ngram_range=(config.ngram_min, config.ngram_max),
        min_df=config.min_df,
        sublinear_tf=config.sublinear_tf,
        max_features=config.max_features,
    )
    X_train_vec = vectorizer.fit_transform(X_train_clean)
    X_test_vec = vectorizer.transform(X_test_clean)

    models = build_models()
    results = []
    fitted_models = {}

    for name, model in models.items():
        model.fit(X_train_vec, y_train)
        fitted_models[name] = model
        results.append(evaluate_model(name, model, X_test_vec, y_test))

    best_name = choose_best_model(results)
    best_model = fitted_models[best_name]
    best_pipeline = Pipeline(
        steps=[
            ("cleaner", cleaner),
            ("tfidf", vectorizer),
            ("classifier", best_model),
        ]
    )

    results_df = pd.DataFrame(
        [
            {
                "model": row["model"],
                "accuracy": row["accuracy"],
                "precision_spam": row["precision_spam"],
                "recall_spam": row["recall_spam"],
                "f1_spam": row["f1_spam"],
                "roc_auc": row.get("roc_auc"),
                "average_precision": row.get("average_precision"),
            }
            for row in results
        ]
    ).sort_values("f1_spam", ascending=False)

    model_path = models_dir / "sms_spam_classifier.joblib"
    joblib.dump(best_pipeline, model_path)

    best_metrics = next(row for row in results if row["model"] == best_name)
    metadata = {
        "project": PROJECT_NAME,
        "stage": STAGE_NAME,
        "run_id": run_id,
        "generated_at": generated_at,
        "data_path": str(data_path),
        "model_path": str(model_path),
        "report_path": str(reports_dir / "treinamento_modelo.pdf"),
        "best_model": best_name,
        "target_mapping": {"ham": 0, "spam": 1},
        "config": asdict(config),
        "dataset": {
            "original_rows": int(original_shape[0]),
            "original_columns": int(original_shape[1]),
            "original_distribution": {k: int(v) for k, v in original_distribution.items()},
            "exact_duplicates_removed": duplicated_count if config.drop_exact_duplicates else 0,
            "modeling_rows": int(cleaned_shape[0]),
            "modeling_columns": int(cleaned_shape[1]),
            "modeling_distribution": {k: int(v) for k, v in cleaned_distribution.items()},
            "train_size": int(len(X_train)),
            "test_size": int(len(X_test)),
            "train_spam": int(sum(y_train)),
            "test_spam": int(sum(y_test)),
        },
        "best_model_metrics": {
            k: v
            for k, v in best_metrics.items()
            if k not in {"classification_report", "confusion_matrix"}
        },
        "all_results": results,
    }

    save_plots(results_df, best_name, best_model, X_test_vec, y_test, figures_dir)
    save_reports_and_registries(
        reports_dir=reports_dir,
        figures_dir=figures_dir,
        results=results,
        results_df=results_df,
        metadata=metadata,
        best_name=best_name,
    )

    return metadata, results_df


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Treina modelos para classificação de SMS spam/ham.")
    parser.add_argument(
        "--data-path",
        type=Path,
        default=Path("data/raw/SMSSpamCollection"),
        help="Caminho para o arquivo SMSSpamCollection.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("."),
        help="Pasta onde modelos e relatórios serão salvos.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = TrainingConfig()
    metadata, results_df = run_training(args.data_path, args.output_dir, config)

    print("\nTreinamento concluído com sucesso.")
    print(f"ID da execução: {metadata['run_id']}")
    print(f"Melhor modelo: {metadata['best_model']}")
    print("\nResumo das métricas da execução atual:")
    print(results_df.to_string(index=False, float_format=lambda value: f"{value:.4f}"))
    print(f"\nModelo salvo em: {metadata['model_path']}")
    print(f"Relatório PDF gerado em: {metadata['report_path']}")
    print("Registros CSV atualizados em: reports/model_experiments_registry.csv e reports/model_runs_registry.csv")


if __name__ == "__main__":
    main()
