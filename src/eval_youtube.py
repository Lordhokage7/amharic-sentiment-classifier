from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Sequence

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.audit_bias import predict_bert, predict_tfidf
from src.baseline import LABELS
from src.config import BERT_MODEL_DIR, MODELS_DIR, RESULTS_DIR
from src.preprocess import configure_windows_utf8

DEFAULT_YOUTUBE_LABELED_CSV = PROJECT_ROOT / "data" / "self_collected" / "youtube_labeled.csv"
DEFAULT_SELF_COLLECTED_CSV = PROJECT_ROOT / "data" / "self_collected" / "self_collected.csv"
DEFAULT_TFIDF_MODEL = MODELS_DIR / "tfidf_lr.joblib"
DEFAULT_METRICS_JSON = RESULTS_DIR / "youtube_metrics.json"
DEFAULT_CM_PNG = RESULTS_DIR / "youtube_cm.png"
DEFAULT_PREDS_CSV = RESULTS_DIR / "youtube_preds.csv"

SELF_COLLECTED_COLUMNS = [
    "text",
    "label",
    "region",
    "language",
    "age_group",
    "source",
    "topic",
    "date",
]


def _compute_overall_metrics(y_true: Sequence[str], y_pred: Sequence[str]) -> Dict[str, Any]:
    """Compute macro-F1, weighted-F1, accuracy, per-class P/R/F1, and confusion matrix."""
    rep = classification_report(
        y_true, y_pred, labels=LABELS, output_dict=True, zero_division=0
    )
    rep_text = classification_report(
        y_true, y_pred, labels=LABELS, digits=4, zero_division=0
    )
    cm = confusion_matrix(y_true, y_pred, labels=LABELS)
    return {
        "n_samples": int(len(y_true)),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, labels=LABELS, average="macro", zero_division=0)),
        "weighted_f1": float(
            f1_score(y_true, y_pred, labels=LABELS, average="weighted", zero_division=0)
        ),
        "per_class": {
            lbl: {
                "precision": float(rep[lbl]["precision"]),
                "recall": float(rep[lbl]["recall"]),
                "f1": float(rep[lbl]["f1-score"]),
                "support": int(rep[lbl]["support"]),
            }
            for lbl in LABELS
        },
        "confusion_matrix": cm.tolist(),
        "classification_report_text": rep_text,
    }


def _compute_topic_metrics(
    df: pd.DataFrame,
    preds_by_model: Dict[str, Sequence[str]],
    min_per_class_f1_rows: int = 15,
) -> Dict[str, Any]:
    """Compute per-topic accuracy and predicted-vs-true distributions (per-class F1 only if >= 15 rows)."""
    work = df.copy()
    for model_key, preds in preds_by_model.items():
        work[f"_{model_key}_pred"] = list(preds)

    topics_out: Dict[str, Any] = {}
    for topic_name, grp in work.groupby("video_topic", sort=True):
        n_rows = int(len(grp))
        y_true = grp["label"].tolist()
        true_counts = {lbl: int((grp["label"] == lbl).sum()) for lbl in LABELS}
        true_dist = {lbl: float(true_counts[lbl] / n_rows) for lbl in LABELS}

        model_entries: Dict[str, Any] = {}
        for model_key in preds_by_model.keys():
            y_pred = grp[f"_{model_key}_pred"].tolist()
            pred_counts = {lbl: int(sum(1 for p in y_pred if p == lbl)) for lbl in LABELS}
            pred_dist = {lbl: float(pred_counts[lbl] / n_rows) for lbl in LABELS}

            entry: Dict[str, Any] = {
                "accuracy": float(accuracy_score(y_true, y_pred)),
                "predicted_counts": pred_counts,
                "predicted_distribution": pred_dist,
            }
            if n_rows >= min_per_class_f1_rows:
                rep = classification_report(
                    y_true, y_pred, labels=LABELS, output_dict=True, zero_division=0
                )
                entry["per_class_f1"] = {lbl: float(rep[lbl]["f1-score"]) for lbl in LABELS}
            model_entries[model_key] = entry

        topics_out[str(topic_name)] = {
            "n_samples": n_rows,
            "true_counts": true_counts,
            "true_distribution": true_dist,
            "models": model_entries,
        }
    return topics_out


def _plot_youtube_cms(
    tfidf_cm: Sequence[Sequence[int]],
    bert_cm: Sequence[Sequence[int]],
    output_path: Path,
) -> None:
    """Plot side-by-side TF-IDF and BERT confusion matrices on YouTube comments."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    for ax, cm_data, title, cmap in (
        (axes[0], np.asarray(tfidf_cm), "TF-IDF + LR (YouTube)", "Blues"),
        (axes[1], np.asarray(bert_cm), "Afro-XLMR BERT (YouTube)", "Greens"),
    ):
        sns.heatmap(
            cm_data,
            annot=True,
            fmt="d",
            cmap=cmap,
            xticklabels=LABELS,
            yticklabels=LABELS,
            cbar=False,
            ax=ax,
        )
        ax.set_title(title, fontsize=12, fontweight="bold")
        ax.set_xlabel("Predicted Label")
        ax.set_ylabel("True Label")

    fig.suptitle("Self-Collected YouTube Comments Confusion Matrices (n=183)", fontsize=13, y=1.02)
    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def export_self_collected_copy(df: pd.DataFrame, output_csv: Path = DEFAULT_SELF_COLLECTED_CSV) -> None:
    """Copy youtube_labeled.csv into data/self_collected/self_collected.csv with standard schema."""
    out = pd.DataFrame(
        {
            "text": df["text"].astype(str),
            "label": df["label"].astype(str),
            "region": "",
            "language": "",
            "age_group": "",
            "source": df["source"].astype(str),
            "topic": df["video_topic"].astype(str),
            "date": df["date"].astype(str),
        },
        columns=SELF_COLLECTED_COLUMNS,
    )
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(output_csv, index=False, encoding="utf-8")


def run_youtube_eval(
    youtube_csv: Path = DEFAULT_YOUTUBE_LABELED_CSV,
    self_collected_csv: Path = DEFAULT_SELF_COLLECTED_CSV,
    tfidf_path: Path = DEFAULT_TFIDF_MODEL,
    bert_dir: Path = BERT_MODEL_DIR,
    metrics_json: Path = DEFAULT_METRICS_JSON,
    cm_png: Path = DEFAULT_CM_PNG,
    preds_csv: Path = DEFAULT_PREDS_CSV,
) -> Dict[str, Any]:
    """Evaluate existing TF-IDF and BERT models on youtube_labeled.csv and save artifacts."""
    configure_windows_utf8()

    if not youtube_csv.exists():
        raise FileNotFoundError(f"Missing labeled YouTube CSV at '{youtube_csv}'.")
    if not tfidf_path.exists():
        raise FileNotFoundError(f"Missing TF-IDF model at '{tfidf_path}'.")
    if not bert_dir.exists():
        raise FileNotFoundError(f"Missing BERT model directory at '{bert_dir}'.")

    df = pd.read_csv(youtube_csv, encoding="utf-8")
    df = df.copy()
    df["text"] = df["text"].fillna("").astype(str)
    df["label"] = df["label"].fillna("").astype(str).str.strip().str.lower()
    df["video_topic"] = df["video_topic"].fillna("unspecified").astype(str).str.strip()

    export_self_collected_copy(df, self_collected_csv)
    print(f"Copied {len(df)} rows to standard schema: {self_collected_csv}")

    raw_texts = df["text"].tolist()
    y_true = df["label"].tolist()

    # predict_tfidf and predict_bert apply src.preprocess.clean_text internally.
    tfidf_preds, _ = predict_tfidf(tfidf_path, raw_texts)
    bert_preds, _ = predict_bert(bert_dir, raw_texts)

    tfidf_overall = _compute_overall_metrics(y_true, tfidf_preds)
    bert_overall = _compute_overall_metrics(y_true, bert_preds)
    per_topic = _compute_topic_metrics(
        df, {"tfidf": tfidf_preds, "bert": bert_preds}, min_per_class_f1_rows=15
    )

    _plot_youtube_cms(tfidf_overall["confusion_matrix"], bert_overall["confusion_matrix"], cm_png)

    preds_df = pd.DataFrame(
        {
            "text": raw_texts,
            "true": y_true,
            "tfidf_pred": tfidf_preds,
            "bert_pred": bert_preds,
        }
    )
    preds_csv.parent.mkdir(parents=True, exist_ok=True)
    preds_df.to_csv(preds_csv, index=False, encoding="utf-8")

    payload = {
        "dataset": str(youtube_csv),
        "n_samples": int(len(df)),
        "labels": LABELS,
        "true_label_counts": {lbl: int((df["label"] == lbl).sum()) for lbl in LABELS},
        "models": {
            "tfidf": {k: v for k, v in tfidf_overall.items() if k != "classification_report_text"},
            "bert": {k: v for k, v in bert_overall.items() if k != "classification_report_text"},
        },
        "per_topic": per_topic,
        "outputs": {
            "self_collected_csv": str(self_collected_csv),
            "confusion_matrix_png": str(cm_png),
            "predictions_csv": str(preds_csv),
        },
    }

    metrics_json.parent.mkdir(parents=True, exist_ok=True)
    with metrics_json.open("w", encoding="utf-8") as fh:
        json.dump(payload, fh, ensure_ascii=False, indent=2)

    for name, m in (("TF-IDF", tfidf_overall), ("BERT", bert_overall)):
        print(f"\n=== {name} on YouTube Labeled Set (n={m['n_samples']}) ===")
        print(
            f"Macro-F1: {m['macro_f1']:.4f} | Weighted-F1: {m['weighted_f1']:.4f} | "
            f"Accuracy: {m['accuracy']:.4f}"
        )
        print(m["classification_report_text"])
        print("Confusion Matrix (rows=true, cols=pred):", LABELS)
        print(np.asarray(m["confusion_matrix"]))

    print("\n=== Per-Topic Accuracy & Predicted vs. True Distribution ===")
    for topic_name, tinfo in per_topic.items():
        true_r = {k: round(v, 3) for k, v in tinfo["true_distribution"].items()}
        print(f"\nTopic: {topic_name} (n={tinfo['n_samples']}) | TRUE dist={true_r}")
        for mkey in ("tfidf", "bert"):
            minfo = tinfo["models"][mkey]
            pred_r = {k: round(v, 3) for k, v in minfo["predicted_distribution"].items()}
            extra = (
                f", per_class_f1={ {k: round(v, 3) for k, v in minfo['per_class_f1'].items()} }"
                if "per_class_f1" in minfo
                else " (per-class F1 omitted: < 15 rows)"
            )
            print(
                f"  {mkey.upper():5s}: acc={minfo['accuracy']:.4f} | PRED dist={pred_r}{extra}"
            )

    print(f"\nSaved metrics JSON to: {metrics_json}")
    print(f"Saved CM plot to:      {cm_png}")
    print(f"Saved predictions to:  {preds_csv}")
    return payload


if __name__ == "__main__":
    matplotlib.use("Agg")
    run_youtube_eval()
