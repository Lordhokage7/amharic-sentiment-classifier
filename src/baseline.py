from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)
from sklearn.pipeline import FeatureUnion, Pipeline

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.preprocess import clean_text, configure_windows_utf8, preprocess_texts

LABELS: List[str] = ["positive", "neutral", "negative"]
ID_TO_LABEL: Dict[int, str] = {
    0: "positive",
    1: "neutral",
    2: "negative",
}

DEFAULT_PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
DEFAULT_MODEL_PATH = PROJECT_ROOT / "models" / "tfidf_lr.joblib"
DEFAULT_METRICS_PATH = PROJECT_ROOT / "results" / "tfidf_metrics.json"
DEFAULT_CM_PATH = PROJECT_ROOT / "results" / "tfidf_cm.png"

DEFAULT_C_GRID: List[float] = [0.25, 0.5, 1.0, 2.0, 5.0]
DEFAULT_MAX_FEATURES_GRID: List[Optional[int]] = [10000, 25000, 50000, None]


def resolve_labels(df: pd.DataFrame) -> pd.Series:
    """Resolve sentiment labels to canonical string names (positive/neutral/negative)."""
    if "label_name" in df.columns and df["label_name"].notna().all():
        return df["label_name"].astype(str).str.strip().str.lower()

    if "label" not in df.columns:
        raise ValueError("DataFrame must contain either 'label_name' or 'label' column.")

    series = df["label"]
    if pd.api.types.is_numeric_dtype(series):
        mapped = series.map(ID_TO_LABEL)
        if mapped.isna().any():
            raise ValueError(f"Unexpected numeric label values: {series[mapped.isna()].unique().tolist()}")
        return mapped
    return series.astype(str).str.strip().str.lower()


def load_splits(
    processed_dir: str | Path = DEFAULT_PROCESSED_DIR,
) -> Dict[str, pd.DataFrame]:
    """Load train, val, and test CSV splits and attach cleaned text and canonical labels."""
    base_dir = Path(processed_dir)
    splits: Dict[str, pd.DataFrame] = {}

    for split_name in ("train", "val", "test"):
        csv_path = base_dir / f"{split_name}.csv"
        if not csv_path.exists():
            raise FileNotFoundError(
                f"Missing split CSV at {csv_path}. Run 'python src/data_loader.py' first."
            )
        df = pd.read_csv(csv_path, encoding="utf-8")
        text_col = "tweet" if "tweet" in df.columns else "text"
        if text_col not in df.columns:
            raise ValueError(f"Expected 'tweet' or 'text' column in {csv_path}.")
        df = df.copy()
        df["clean_text"] = preprocess_texts(df[text_col])
        df["target_label"] = resolve_labels(df)
        splits[split_name] = df

    return splits


def build_pipeline(C: float = 1.0, max_features: Optional[int] = None) -> Pipeline:
    """Build the FeatureUnion (char_wb 2-5 + word 1-2 TF-IDF) + LogisticRegression pipeline."""
    char_vec = TfidfVectorizer(
        analyzer="char_wb",
        ngram_range=(2, 5),
        lowercase=False,
        max_features=max_features,
    )
    word_vec = TfidfVectorizer(
        analyzer="word",
        ngram_range=(1, 2),
        token_pattern=r"\S+",
        lowercase=False,
        max_features=max_features,
    )
    features = FeatureUnion(
        transformer_list=[
            ("char", char_vec),
            ("word", word_vec),
        ]
    )
    clf = LogisticRegression(
        C=C,
        class_weight="balanced",
        max_iter=1000,
        random_state=42,
    )
    return Pipeline([("features", features), ("clf", clf)])


def tune_and_train(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    c_grid: Sequence[float] = DEFAULT_C_GRID,
    max_features_grid: Sequence[Optional[int]] = DEFAULT_MAX_FEATURES_GRID,
) -> Tuple[Pipeline, Dict[str, Any], pd.DataFrame]:
    """Grid-search C and max_features on validation macro-F1 with zero test leakage."""
    X_train = train_df["clean_text"].tolist()
    y_train = train_df["target_label"].tolist()
    X_val = val_df["clean_text"].tolist()
    y_val = val_df["target_label"].tolist()

    records: List[Dict[str, Any]] = []
    best_score = -1.0
    best_model: Optional[Pipeline] = None
    best_params: Dict[str, Any] = {}

    for max_feat in max_features_grid:
        for c_val in c_grid:
            model = build_pipeline(C=c_val, max_features=max_feat)
            model.fit(X_train, y_train)
            val_preds = model.predict(X_val)
            macro_f1 = float(f1_score(y_val, val_preds, labels=LABELS, average="macro", zero_division=0))
            weighted_f1 = float(f1_score(y_val, val_preds, labels=LABELS, average="weighted", zero_division=0))

            records.append(
                {
                    "C": float(c_val),
                    "max_features": max_feat if max_feat is not None else "None",
                    "val_macro_f1": macro_f1,
                    "val_weighted_f1": weighted_f1,
                }
            )
            if macro_f1 > best_score:
                best_score = macro_f1
                best_model = model
                best_params = {"C": float(c_val), "max_features": max_feat}

    assert best_model is not None
    tuning_df = pd.DataFrame(records).sort_values("val_macro_f1", ascending=False).reset_index(drop=True)
    return best_model, best_params, tuning_df


def evaluate_split(
    model: Pipeline,
    texts: Sequence[str],
    y_true: Sequence[str],
    labels: Sequence[str] = LABELS,
) -> Dict[str, Any]:
    """Compute macro-F1, weighted-F1, per-class P/R/F1, and confusion matrix."""
    y_pred = model.predict(list(texts))
    report_dict = classification_report(
        y_true,
        y_pred,
        labels=list(labels),
        output_dict=True,
        zero_division=0,
    )
    report_text = classification_report(
        y_true,
        y_pred,
        labels=list(labels),
        digits=4,
        zero_division=0,
    )
    cm = confusion_matrix(y_true, y_pred, labels=list(labels))

    per_class = {
        lbl: {
            "precision": float(report_dict[lbl]["precision"]),
            "recall": float(report_dict[lbl]["recall"]),
            "f1": float(report_dict[lbl]["f1-score"]),
            "support": int(report_dict[lbl]["support"]),
        }
        for lbl in labels
    }

    return {
        "n_samples": int(len(y_true)),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, labels=list(labels), average="macro", zero_division=0)),
        "weighted_f1": float(f1_score(y_true, y_pred, labels=list(labels), average="weighted", zero_division=0)),
        "per_class": per_class,
        "confusion_matrix": cm.tolist(),
        "classification_report_text": report_text,
    }


def plot_confusion_matrices(
    val_cm: Sequence[Sequence[int]],
    test_cm: Sequence[Sequence[int]],
    labels: Sequence[str] = LABELS,
    output_path: Optional[str | Path] = DEFAULT_CM_PATH,
    show: bool = False,
) -> plt.Figure:
    """Plot validation and test confusion matrices side-by-side and save to PNG."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    for ax, cm_data, title in (
        (axes[0], np.asarray(val_cm), "Validation Confusion Matrix"),
        (axes[1], np.asarray(test_cm), "Test Confusion Matrix"),
    ):
        sns.heatmap(
            cm_data,
            annot=True,
            fmt="d",
            cmap="Blues",
            xticklabels=list(labels),
            yticklabels=list(labels),
            cbar=False,
            ax=ax,
        )
        ax.set_title(title, fontsize=12, fontweight="bold")
        ax.set_xlabel("Predicted Label")
        ax.set_ylabel("True Label")

    fig.suptitle("TF-IDF (char 2-5 + word 1-2) + Logistic Regression", fontsize=13, y=1.02)
    fig.tight_layout()

    if output_path is not None:
        out_file = Path(output_path)
        out_file.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_file, dpi=150, bbox_inches="tight")

    if not show:
        plt.close(fig)
    return fig


def get_top_features(model: Pipeline, top_n: int = 15) -> Dict[str, Dict[str, pd.DataFrame]]:
    """Return top_n positive and negative weighted features for each class."""
    features_union = model.named_steps["features"]
    clf = model.named_steps["clf"]
    feature_names = features_union.get_feature_names_out()
    classes = list(clf.classes_)

    result: Dict[str, Dict[str, pd.DataFrame]] = {}
    for idx, cls_name in enumerate(classes):
        coefs = clf.coef_[idx]
        top_pos_idx = np.argsort(coefs)[-top_n:][::-1]
        top_neg_idx = np.argsort(coefs)[:top_n]

        pos_df = pd.DataFrame(
            {
                "feature": feature_names[top_pos_idx],
                "weight": coefs[top_pos_idx],
            }
        )
        neg_df = pd.DataFrame(
            {
                "feature": feature_names[top_neg_idx],
                "weight": coefs[top_neg_idx],
            }
        )
        result[str(cls_name)] = {"positive": pos_df, "negative": neg_df}

    return result


def run_baseline(
    processed_dir: str | Path = DEFAULT_PROCESSED_DIR,
    model_path: str | Path = DEFAULT_MODEL_PATH,
    metrics_path: str | Path = DEFAULT_METRICS_PATH,
    cm_path: str | Path = DEFAULT_CM_PATH,
    show_plot: bool = False,
) -> Dict[str, Any]:
    """Train, tune on val, evaluate on val/test, and save model, metrics, and CM plot."""
    configure_windows_utf8()

    splits = load_splits(processed_dir)
    train_df, val_df, test_df = splits["train"], splits["val"], splits["test"]

    print(
        f"Loaded splits -> train: {len(train_df)}, val: {len(val_df)}, test: {len(test_df)}"
    )
    print("Tuning C and max_features on validation split (macro-F1)...")

    best_model, best_params, tuning_df = tune_and_train(train_df, val_df)
    print(f"Best hyperparameters: {best_params}")

    val_metrics = evaluate_split(best_model, val_df["clean_text"].tolist(), val_df["target_label"].tolist())
    test_metrics = evaluate_split(best_model, test_df["clean_text"].tolist(), test_df["target_label"].tolist())

    print("\n=== Validation Metrics ===")
    print(f"Macro-F1:    {val_metrics['macro_f1']:.4f}")
    print(f"Weighted-F1: {val_metrics['weighted_f1']:.4f}")
    print(val_metrics["classification_report_text"])
    print("Confusion Matrix (rows=true, cols=pred):", LABELS)
    print(np.asarray(val_metrics["confusion_matrix"]))

    print("\n=== Test Metrics ===")
    print(f"Macro-F1:    {test_metrics['macro_f1']:.4f}")
    print(f"Weighted-F1: {test_metrics['weighted_f1']:.4f}")
    print(test_metrics["classification_report_text"])
    print("Confusion Matrix (rows=true, cols=pred):", LABELS)
    print(np.asarray(test_metrics["confusion_matrix"]))

    model_out = Path(model_path)
    model_out.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(best_model, model_out)
    print(f"\nSaved model to: {model_out}")

    plot_confusion_matrices(
        val_metrics["confusion_matrix"],
        test_metrics["confusion_matrix"],
        labels=LABELS,
        output_path=cm_path,
        show=show_plot,
    )
    print(f"Saved confusion matrix plot to: {cm_path}")

    metrics_payload = {
        "model": "TF-IDF (char_wb 2-5 + word 1-2) + LogisticRegression(class_weight='balanced')",
        "labels": LABELS,
        "best_params": best_params,
        "tuning_results": tuning_df.to_dict(orient="records"),
        "val": {k: v for k, v in val_metrics.items() if k != "classification_report_text"},
        "test": {k: v for k, v in test_metrics.items() if k != "classification_report_text"},
    }

    metrics_out = Path(metrics_path)
    metrics_out.parent.mkdir(parents=True, exist_ok=True)
    with metrics_out.open("w", encoding="utf-8") as fh:
        json.dump(metrics_payload, fh, ensure_ascii=False, indent=2)
    print(f"Saved metrics JSON to: {metrics_out}")

    return {
        "model": best_model,
        "best_params": best_params,
        "tuning_df": tuning_df,
        "val_metrics": val_metrics,
        "test_metrics": test_metrics,
        "metrics_payload": metrics_payload,
    }


if __name__ == "__main__":
    import matplotlib

    matplotlib.use("Agg")
    run_baseline(show_plot=False)
