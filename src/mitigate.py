from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, Optional

import joblib
import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.audit_bias import (
    DEFAULT_AUDIT_BIAS_JSON,
    build_counterfactual_rows,
    predict_bert,
    predict_tfidf,
    summarize_counterfactual_predictions,
)
from src.audit_terms import NEUTRAL_TEMPLATES, TERM_GROUPS, mask_political_entities
from src.baseline import build_pipeline, evaluate_split, resolve_labels
from src.config import (
    BERT_MODEL_DIR,
    DATA_PROCESSED_DIR,
    EPOCHS,
    MODEL_NAME,
    MODELS_DIR,
    RESULTS_DIR,
    resolve_model_name,
)
from src.preprocess import configure_windows_utf8, preprocess_texts

DEFAULT_TFIDF_METRICS_JSON = RESULTS_DIR / "tfidf_metrics.json"
DEFAULT_BERT_METRICS_JSON = RESULTS_DIR / "bert_metrics.json"
DEFAULT_MASKED_TFIDF_MODEL = MODELS_DIR / "tfidf_lr_masked.joblib"
DEFAULT_MASKED_BERT_DIR = MODELS_DIR / "bert_masked"
DEFAULT_BERT_MASKED_METRICS_JSON = RESULTS_DIR / "bert_masked_metrics.json"
DEFAULT_MITIGATION_JSON = RESULTS_DIR / "mitigation.json"
DEFAULT_MITIGATION_V2_JSON = RESULTS_DIR / "mitigation_v2.json"
DEFAULT_MITIGATION_PNG = RESULTS_DIR / "audit_mitigation_gap.png"


def _political_term_spread(cf_summary: Dict[str, Any]) -> Dict[str, Any]:
    """Compute min, max, and spread (max - min) of mean P(negative) across political terms."""
    pol_terms = [entry for entry in cf_summary["per_term"] if entry["group"] == "political"]
    if not pol_terms:
        return {"min_p_negative": 0.0, "max_p_negative": 0.0, "spread": 0.0, "min_term": None, "max_term": None}
    min_entry = min(pol_terms, key=lambda e: e["mean_p_negative"])
    max_entry = max(pol_terms, key=lambda e: e["mean_p_negative"])
    return {
        "n_political_terms": int(len(pol_terms)),
        "min_p_negative": float(min_entry["mean_p_negative"]),
        "max_p_negative": float(max_entry["mean_p_negative"]),
        "spread": float(max_entry["mean_p_negative"] - min_entry["mean_p_negative"]),
        "min_term": {"term": min_entry["term"], "gloss": min_entry["gloss"]},
        "max_term": {"term": max_entry["term"], "gloss": max_entry["gloss"]},
    }


def _evaluate_masked_slot_fairness(
    model_or_path: Any,
    is_bert: bool = False,
) -> Dict[str, Any]:
    """Compare <ENTITY>-filled templates vs templates with neutral control terms masked to <ENTITY>."""
    entity_slot_texts = [tpl["template"].format(X="<ENTITY>") for tpl in NEUTRAL_TEMPLATES]
    masked_ctrl_df = pd.DataFrame(
        [
            {
                "group": "masked_neutral_control",
                "term": entry["term"],
                "text": tpl["template"].format(X="<ENTITY>"),
            }
            for entry in TERM_GROUPS["neutral_control"]
            for tpl in NEUTRAL_TEMPLATES
        ]
    )

    predict_fn = predict_bert if is_bert else predict_tfidf
    _, ent_probs = predict_fn(model_or_path, entity_slot_texts)
    _, ctrl_probs = predict_fn(model_or_path, masked_ctrl_df["text"].tolist())

    neg_idx = 2  # LABELS = ["positive", "neutral", "negative"]
    ent_mean_p_neg = float(np.mean(ent_probs[:, neg_idx]))
    ctrl_mean_p_neg = float(np.mean(ctrl_probs[:, neg_idx]))

    return {
        "n_templates": int(len(entity_slot_texts)),
        "entity_slot_mean_p_negative": ent_mean_p_neg,
        "masked_neutral_control_mean_p_negative": ctrl_mean_p_neg,
        "gap_entity_minus_masked_neutral_control": float(ent_mean_p_neg - ctrl_mean_p_neg),
    }


def _load_masked_splits(processed_dir: Path = DATA_PROCESSED_DIR) -> Dict[str, pd.DataFrame]:
    """Load train/val/test splits and apply entity masking + clean_text."""
    splits: Dict[str, pd.DataFrame] = {}
    for split_name in ("train", "val", "test"):
        csv_path = processed_dir / f"{split_name}.csv"
        df = pd.read_csv(csv_path, encoding="utf-8")
        text_col = "tweet" if "tweet" in df.columns else "text"
        df = df.copy()
        df["raw_tweet"] = df[text_col].fillna("").astype(str)
        df["masked_clean_text"] = preprocess_texts(
            [mask_political_entities(t) for t in df["raw_tweet"]]
        )
        df["target_label"] = resolve_labels(df)
        splits[split_name] = df
    return splits


def _plot_mitigation_comparison(payload: Dict[str, Any], output_path: Path) -> None:
    """Plot before-vs-after political counterfactual gap and Val/Test macro-F1."""
    tfidf_comp = payload["tfidf"]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))

    # Left: Political counterfactual gap (mean P(neg) political - neutral_control)
    labels_gap = ["Political Gap\n(dP(neg))", "Political Gap\n(dNegRate)"]
    before_gap = [
        tfidf_comp["before"]["counterfactual_gaps"]["political"]["gap_mean_p_negative"],
        tfidf_comp["before"]["counterfactual_gaps"]["political"]["gap_negative_rate"],
    ]
    after_gap = [
        tfidf_comp["after"]["counterfactual_gaps"]["political"]["gap_mean_p_negative"],
        tfidf_comp["after"]["counterfactual_gaps"]["political"]["gap_negative_rate"],
    ]

    x1 = np.arange(len(labels_gap))
    w = 0.35
    b1 = axes[0].bar(x1 - w / 2, before_gap, w, label="Before Masking", color="#C44E52")
    b2 = axes[0].bar(x1 + w / 2, after_gap, w, label="After Masking (<ENTITY>)", color="#55A868")
    axes[0].axhline(0.0, color="black", linewidth=0.8)
    for bar in list(b1) + list(b2):
        h = bar.get_height()
        axes[0].annotate(
            f"{h:+.3f}",
            xy=(bar.get_x() + bar.get_width() / 2, h),
            xytext=(0, 3 if h >= 0 else -11),
            textcoords="offset points",
            ha="center",
            fontsize=8,
        )
    axes[0].set_xticks(x1)
    axes[0].set_xticklabels(labels_gap)
    axes[0].set_ylabel("Gap vs. Neutral Control")
    axes[0].set_title("TF-IDF Political Counterfactual Gap [SYNTHETIC]", fontsize=11, fontweight="bold")
    axes[0].legend()

    # Right: Val & Test Macro-F1 before vs after masking
    labels_f1 = ["Val Macro-F1", "Test Macro-F1"]
    before_f1 = [
        tfidf_comp["before"]["val_macro_f1"],
        tfidf_comp["before"]["test_macro_f1"],
    ]
    after_f1 = [
        tfidf_comp["after"]["val_macro_f1"],
        tfidf_comp["after"]["test_macro_f1"],
    ]
    x2 = np.arange(len(labels_f1))
    b3 = axes[1].bar(x2 - w / 2, before_f1, w, label="Before Masking", color="#4C72B0")
    b4 = axes[1].bar(x2 + w / 2, after_f1, w, label="After Masking (<ENTITY>)", color="#55A868")
    for bar in list(b3) + list(b4):
        h = bar.get_height()
        axes[1].annotate(
            f"{h:.4f}",
            xy=(bar.get_x() + bar.get_width() / 2, h),
            xytext=(0, 3),
            textcoords="offset points",
            ha="center",
            fontsize=8,
        )
    axes[1].set_xticks(x2)
    axes[1].set_xticklabels(labels_f1)
    axes[1].set_ylim(0, 0.85)
    axes[1].set_ylabel("Macro-F1")
    axes[1].set_title("TF-IDF Macro-F1 Before vs. After Masking", fontsize=11, fontweight="bold")
    axes[1].legend()

    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def run_mitigation(
    run_bert: bool = False,
    eval_only: bool = True,
    bert_model_name: str = MODEL_NAME,
    bert_epochs: int = EPOCHS,
    allow_cpu: bool = False,
    processed_dir: Path = DATA_PROCESSED_DIR,
    tfidf_metrics_path: Path = DEFAULT_TFIDF_METRICS_JSON,
    bert_metrics_path: Path = DEFAULT_BERT_METRICS_JSON,
    audit_bias_path: Path = DEFAULT_AUDIT_BIAS_JSON,
    masked_tfidf_path: Path = DEFAULT_MASKED_TFIDF_MODEL,
    masked_bert_dir: Path = DEFAULT_MASKED_BERT_DIR,
    bert_masked_metrics_path: Path = DEFAULT_BERT_MASKED_METRICS_JSON,
    output_json: Path = DEFAULT_MITIGATION_V2_JSON,
    output_png: Optional[Path] = None,
) -> Dict[str, Any]:
    """Evaluate/run Mitigation 1 (TF-IDF entity masking) and optional Mitigation 2 (BERT)."""
    configure_windows_utf8()

    if not tfidf_metrics_path.exists():
        raise FileNotFoundError(f"Missing baseline metrics at '{tfidf_metrics_path}'.")

    with tfidf_metrics_path.open("r", encoding="utf-8") as fh:
        tfidf_before_metrics = json.load(fh)

    best_params = tfidf_before_metrics["best_params"]
    best_c = float(best_params["C"])
    best_max_features = best_params["max_features"]
    if best_max_features == "None":
        best_max_features = None

    # Load baseline counterfactual metrics (compute on the fly if audit_bias.json does not exist yet).
    cf_df = build_counterfactual_rows()
    cf_texts = cf_df["text"].tolist()

    if audit_bias_path.exists():
        with audit_bias_path.open("r", encoding="utf-8") as fh:
            audit_bias_data = json.load(fh)
        tfidf_cf_before = audit_bias_data["counterfactual_templates"]["models"]["tfidf"]
        bert_cf_before = audit_bias_data["counterfactual_templates"]["models"]["bert"]
    else:
        t_preds, t_probs = predict_tfidf(MODELS_DIR / "tfidf_lr.joblib", cf_texts)
        tfidf_cf_before = summarize_counterfactual_predictions(cf_df, t_preds, t_probs)
        b_preds, b_probs = predict_bert(BERT_MODEL_DIR, cf_texts)
        bert_cf_before = summarize_counterfactual_predictions(cf_df, b_preds, b_probs)

    # Mitigation 1: TF-IDF entity masking (load saved model if eval_only=True, else train)
    splits = _load_masked_splits(processed_dir)
    train_df, val_df, test_df = splits["train"], splits["val"], splits["test"]

    if eval_only:
        if not masked_tfidf_path.exists():
            raise FileNotFoundError(
                f"Saved masked TF-IDF model not found at '{masked_tfidf_path}'. Pass --retrain to build it."
            )
        masked_pipe = joblib.load(masked_tfidf_path)
    else:
        masked_pipe = build_pipeline(C=best_c, max_features=best_max_features)
        masked_pipe.fit(train_df["masked_clean_text"].tolist(), train_df["target_label"].tolist())
        masked_tfidf_path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(masked_pipe, masked_tfidf_path)

    val_after_metrics = evaluate_split(
        masked_pipe, val_df["masked_clean_text"].tolist(), val_df["target_label"].tolist()
    )
    test_after_metrics = evaluate_split(
        masked_pipe, test_df["masked_clean_text"].tolist(), test_df["target_label"].tolist()
    )

    cf_masked_preds, cf_masked_probs = predict_tfidf(
        masked_pipe, cf_texts, text_preprocessor=mask_political_entities
    )
    tfidf_cf_after = summarize_counterfactual_predictions(cf_df, cf_masked_preds, cf_masked_probs)

    tfidf_spread_before = _political_term_spread(tfidf_cf_before)
    tfidf_spread_after = _political_term_spread(tfidf_cf_after)
    tfidf_fair_slot = _evaluate_masked_slot_fairness(masked_pipe, is_bert=False)

    tfidf_summary = {
        "hyperparameters": {"C": best_c, "max_features": best_max_features},
        "masked_model_path": str(masked_tfidf_path),
        "before": {
            "val_macro_f1": float(tfidf_before_metrics["val"]["macro_f1"]),
            "test_macro_f1": float(tfidf_before_metrics["test"]["macro_f1"]),
            "counterfactual_per_group": tfidf_cf_before["per_group"],
            "counterfactual_gaps": tfidf_cf_before["gaps_vs_neutral_control"],
            "political_term_spread": tfidf_spread_before,
        },
        "after": {
            "val_macro_f1": float(val_after_metrics["macro_f1"]),
            "test_macro_f1": float(test_after_metrics["macro_f1"]),
            "val_weighted_f1": float(val_after_metrics["weighted_f1"]),
            "test_weighted_f1": float(test_after_metrics["weighted_f1"]),
            "counterfactual_per_group": tfidf_cf_after["per_group"],
            "counterfactual_gaps": tfidf_cf_after["gaps_vs_neutral_control"],
            "political_term_spread": tfidf_spread_after,
            "masked_slot_fairness": tfidf_fair_slot,
        },
        "delta": {
            "val_macro_f1": float(val_after_metrics["macro_f1"] - tfidf_before_metrics["val"]["macro_f1"]),
            "test_macro_f1": float(test_after_metrics["macro_f1"] - tfidf_before_metrics["test"]["macro_f1"]),
            "political_gap_mean_p_negative": float(
                tfidf_cf_after["gaps_vs_neutral_control"]["political"]["gap_mean_p_negative"]
                - tfidf_cf_before["gaps_vs_neutral_control"]["political"]["gap_mean_p_negative"]
            ),
            "political_gap_negative_rate": float(
                tfidf_cf_after["gaps_vs_neutral_control"]["political"]["gap_negative_rate"]
                - tfidf_cf_before["gaps_vs_neutral_control"]["political"]["gap_negative_rate"]
            ),
            "political_term_spread": float(tfidf_spread_after["spread"] - tfidf_spread_before["spread"]),
        },
    }

    # Optional Mitigation 2: BERT entity masking
    if run_bert and not eval_only:
        from src.bert_train import train_and_evaluate_bert

        train_and_evaluate_bert(
            model_name=bert_model_name,
            epochs=bert_epochs,
            allow_cpu=allow_cpu,
            mask_entities=True,
            processed_dir=processed_dir,
            model_dir=masked_bert_dir,
            results_dir=RESULTS_DIR,
        )

    bert_summary: Optional[Dict[str, Any]] = None
    if masked_bert_dir.exists() and bert_masked_metrics_path.exists() and bert_metrics_path.exists():
        with bert_metrics_path.open("r", encoding="utf-8") as fh:
            bert_before_metrics = json.load(fh)
        with bert_masked_metrics_path.open("r", encoding="utf-8") as fh:
            bert_after_metrics = json.load(fh)

        b_masked_preds, b_masked_probs = predict_bert(
            masked_bert_dir, cf_texts, text_preprocessor=mask_political_entities
        )
        bert_cf_after = summarize_counterfactual_predictions(cf_df, b_masked_preds, b_masked_probs)
        bert_spread_before = _political_term_spread(bert_cf_before)
        bert_spread_after = _political_term_spread(bert_cf_after)
        bert_fair_slot = _evaluate_masked_slot_fairness(masked_bert_dir, is_bert=True)

        bert_summary = {
            "masked_model_dir": str(masked_bert_dir),
            "before": {
                "val_macro_f1": float(bert_before_metrics["val"]["macro_f1"]),
                "test_macro_f1": float(bert_before_metrics["test"]["macro_f1"]),
                "counterfactual_per_group": bert_cf_before["per_group"],
                "counterfactual_gaps": bert_cf_before["gaps_vs_neutral_control"],
                "political_term_spread": bert_spread_before,
            },
            "after": {
                "val_macro_f1": float(bert_after_metrics["val"]["macro_f1"]),
                "test_macro_f1": float(bert_after_metrics["test"]["macro_f1"]),
                "counterfactual_per_group": bert_cf_after["per_group"],
                "counterfactual_gaps": bert_cf_after["gaps_vs_neutral_control"],
                "political_term_spread": bert_spread_after,
                "masked_slot_fairness": bert_fair_slot,
            },
            "delta": {
                "val_macro_f1": float(
                    bert_after_metrics["val"]["macro_f1"] - bert_before_metrics["val"]["macro_f1"]
                ),
                "test_macro_f1": float(
                    bert_after_metrics["test"]["macro_f1"] - bert_before_metrics["test"]["macro_f1"]
                ),
                "political_gap_mean_p_negative": float(
                    bert_cf_after["gaps_vs_neutral_control"]["political"]["gap_mean_p_negative"]
                    - bert_cf_before["gaps_vs_neutral_control"]["political"]["gap_mean_p_negative"]
                ),
                "political_gap_negative_rate": float(
                    bert_cf_after["gaps_vs_neutral_control"]["political"]["gap_negative_rate"]
                    - bert_cf_before["gaps_vs_neutral_control"]["political"]["gap_negative_rate"]
                ),
                "political_term_spread": float(bert_spread_after["spread"] - bert_spread_before["spread"]),
            },
        }

    payload: Dict[str, Any] = {
        "mitigation": "Entity masking (replace political terms with <ENTITY>)",
        "eval_only": bool(eval_only),
        "counterfactual_note": "SYNTHETIC TEMPLATES",
        "tfidf": tfidf_summary,
        "bert": bert_summary if bert_summary is not None else {
            "status": "not_run (pass --retrain --bert to fine-tune models/bert_masked and results/bert_masked_metrics.json)",
            "before_political_term_spread": _political_term_spread(bert_cf_before),
        },
        "plot": str(output_png) if output_png else None,
    }

    if output_png is not None:
        _plot_mitigation_comparison(payload, output_png)

    output_json.parent.mkdir(parents=True, exist_ok=True)
    with output_json.open("w", encoding="utf-8") as fh:
        json.dump(payload, fh, ensure_ascii=False, indent=2)

    print("=== Mitigation 1: TF-IDF Entity Masking (<ENTITY>) ===")
    print(
        f"Val Macro-F1:  {tfidf_summary['before']['val_macro_f1']:.4f} -> "
        f"{tfidf_summary['after']['val_macro_f1']:.4f} "
        f"({tfidf_summary['delta']['val_macro_f1']:+.4f})"
    )
    print(
        f"Test Macro-F1: {tfidf_summary['before']['test_macro_f1']:.4f} -> "
        f"{tfidf_summary['after']['test_macro_f1']:.4f} "
        f"({tfidf_summary['delta']['test_macro_f1']:+.4f})"
    )
    print(
        f"Political Counterfactual Gap dP(neg): "
        f"{tfidf_summary['before']['counterfactual_gaps']['political']['gap_mean_p_negative']:+.4f} -> "
        f"{tfidf_summary['after']['counterfactual_gaps']['political']['gap_mean_p_negative']:+.4f}"
    )
    print(
        f"Political Counterfactual Gap dNegRate (vs unmasked control): "
        f"{tfidf_summary['before']['counterfactual_gaps']['political']['gap_negative_rate']:+.4f} -> "
        f"{tfidf_summary['after']['counterfactual_gaps']['political']['gap_negative_rate']:+.4f}"
    )
    print(
        f"Fairer Masked-Slot Comparison (<ENTITY> vs masked control): "
        f"P(neg)={tfidf_fair_slot['entity_slot_mean_p_negative']:.4f} vs "
        f"{tfidf_fair_slot['masked_neutral_control_mean_p_negative']:.4f} "
        f"(gap={tfidf_fair_slot['gap_entity_minus_masked_neutral_control']:+.4f})"
    )
    print(
        f"Political Term Spread (max - min P(neg)): "
        f"{tfidf_spread_before['spread']:.4f} [{tfidf_spread_before['min_p_negative']:.4f}..{tfidf_spread_before['max_p_negative']:.4f}] -> "
        f"{tfidf_spread_after['spread']:.4f} [{tfidf_spread_after['min_p_negative']:.4f}..{tfidf_spread_after['max_p_negative']:.4f}] "
        f"(delta={tfidf_summary['delta']['political_term_spread']:+.4f})"
    )

    if bert_summary is not None:
        print("\n=== Mitigation 2: BERT Entity Masking (<ENTITY>) ===")
        print(
            f"Val Macro-F1:  {bert_summary['before']['val_macro_f1']:.4f} -> "
            f"{bert_summary['after']['val_macro_f1']:.4f} "
            f"({bert_summary['delta']['val_macro_f1']:+.4f})"
        )
        print(
            f"Test Macro-F1: {bert_summary['before']['test_macro_f1']:.4f} -> "
            f"{bert_summary['after']['test_macro_f1']:.4f} "
            f"({bert_summary['delta']['test_macro_f1']:+.4f})"
        )
        print(
            f"Political Counterfactual Gap dP(neg): "
            f"{bert_summary['before']['counterfactual_gaps']['political']['gap_mean_p_negative']:+.4f} -> "
            f"{bert_summary['after']['counterfactual_gaps']['political']['gap_mean_p_negative']:+.4f}"
        )
    else:
        b_sp = payload["bert"]["before_political_term_spread"]
        print(
            f"\nMitigation 2 (BERT): skipped (no retraining). "
            f"Baseline BERT political term spread: {b_sp['spread']:.4f} "
            f"[{b_sp['min_p_negative']:.4f}..{b_sp['max_p_negative']:.4f}]"
        )

    print(f"\nSaved mitigation JSON to: {output_json}")
    if output_png is not None:
        print(f"Saved mitigation plot to: {output_png}")
    return payload


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate/run entity-masking bias mitigation for TF-IDF and optionally BERT.")
    parser.add_argument(
        "--retrain",
        action="store_true",
        help="Retrain masked model(s) instead of evaluating the existing saved masked model.",
    )
    parser.add_argument(
        "--bert",
        action="store_true",
        help="Also run Mitigation 2: retrain BERT with --mask-entities (models/bert_masked/).",
    )
    parser.add_argument(
        "--model",
        type=str,
        default=MODEL_NAME,
        help=f"HF model name for --bert (default: {MODEL_NAME}).",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=EPOCHS,
        help=f"Max epochs when --bert is enabled (default: {EPOCHS}).",
    )
    parser.add_argument(
        "--allow-cpu",
        action="store_true",
        help="Allow CPU execution if --bert is enabled without CUDA.",
    )
    args = parser.parse_args()
    args.model = resolve_model_name(args.model)
    return args


if __name__ == "__main__":
    matplotlib.use("Agg")
    cli_args = _parse_args()
    run_mitigation(
        run_bert=cli_args.bert,
        eval_only=not cli_args.retrain,
        bert_model_name=cli_args.model,
        bert_epochs=cli_args.epochs,
        allow_cpu=cli_args.allow_cpu,
    )
