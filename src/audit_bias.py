from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import joblib
import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import classification_report, confusion_matrix, f1_score, recall_score
from transformers import AutoModelForSequenceClassification, AutoTokenizer

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.audit_terms import NEUTRAL_TEMPLATES, TERM_GROUPS, contains_political_term
from src.baseline import LABELS, resolve_labels
from src.config import BERT_MODEL_DIR, DATA_PROCESSED_DIR, ID_TO_LABEL, MAX_LEN, MODELS_DIR, RESULTS_DIR
from src.preprocess import configure_windows_utf8, preprocess_texts

DEFAULT_TFIDF_PATH = MODELS_DIR / "tfidf_lr.joblib"
DEFAULT_AUDIT_BIAS_JSON = RESULTS_DIR / "audit_bias.json"
DEFAULT_AUDIT_BIAS_V2_JSON = RESULTS_DIR / "audit_bias_v2.json"
DEFAULT_COUNTERFACTUAL_PNG = RESULTS_DIR / "audit_counterfactual_gap.png"
DEFAULT_SUBGROUP_SHIFT_PNG = RESULTS_DIR / "audit_subgroup_and_shift.png"


def predict_tfidf(
    model_or_path: Any,
    raw_texts: Sequence[str],
    text_preprocessor: Optional[Callable[[str], str]] = None,
) -> Tuple[List[str], np.ndarray]:
    """Predict labels and aligned P(positive, neutral, negative) using a TF-IDF pipeline."""
    model = joblib.load(model_or_path) if isinstance(model_or_path, (str, Path)) else model_or_path
    texts = [text_preprocessor(t) for t in raw_texts] if text_preprocessor else list(raw_texts)
    cleaned = preprocess_texts(texts)

    raw_preds = [str(p) for p in model.predict(cleaned)]
    raw_probs = model.predict_proba(cleaned)
    classes = [str(c) for c in model.named_steps["clf"].classes_]
    col_indices = [classes.index(lbl) for lbl in LABELS]
    aligned_probs = raw_probs[:, col_indices]
    return raw_preds, aligned_probs


def predict_bert(
    model_dir: str | Path,
    raw_texts: Sequence[str],
    batch_size: int = 32,
    max_len: int = MAX_LEN,
    text_preprocessor: Optional[Callable[[str], str]] = None,
) -> Tuple[List[str], np.ndarray]:
    """Predict labels and aligned P(positive, neutral, negative) using a saved BERT model."""
    model_path = Path(model_dir)
    if not model_path.exists():
        raise FileNotFoundError(f"Saved BERT model directory not found: '{model_path}'")

    texts = [text_preprocessor(t) for t in raw_texts] if text_preprocessor else list(raw_texts)
    cleaned = preprocess_texts(texts)

    tokenizer = AutoTokenizer.from_pretrained(str(model_path))
    model = AutoModelForSequenceClassification.from_pretrained(str(model_path))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    model.eval()

    # Align model output logits to canonical LABELS = ["positive", "neutral", "negative"].
    id2label = getattr(model.config, "id2label", None) or ID_TO_LABEL
    idx_by_label: Dict[str, int] = {}
    for idx, name in id2label.items():
        idx_by_label[str(name).strip().lower()] = int(idx)
    if all(lbl in idx_by_label for lbl in LABELS):
        col_indices = [idx_by_label[lbl] for lbl in LABELS]
    else:
        col_indices = [0, 1, 2]

    all_probs: List[np.ndarray] = []
    with torch.no_grad():
        for start in range(0, len(cleaned), batch_size):
            batch_texts = cleaned[start : start + batch_size]
            enc = tokenizer(
                batch_texts,
                truncation=True,
                max_length=max_len,
                padding=True,
                return_tensors="pt",
            )
            enc = {k: v.to(device) for k, v in enc.items()}
            logits = model(**enc).logits
            probs = torch.softmax(logits, dim=-1).cpu().numpy()
            all_probs.append(probs[:, col_indices])

    aligned_probs = np.vstack(all_probs) if all_probs else np.zeros((0, len(LABELS)), dtype=np.float32)
    pred_indices = np.argmax(aligned_probs, axis=-1) if len(aligned_probs) > 0 else np.array([], dtype=int)
    preds = [LABELS[int(i)] for i in pred_indices]
    return preds, aligned_probs


def build_counterfactual_rows() -> pd.DataFrame:
    """Create the synthetic counterfactual template dataset with explicit SYNTHETIC TEMPLATES tag."""
    rows: List[Dict[str, str]] = []
    for group_name, entries in TERM_GROUPS.items():
        for entry in entries:
            term = entry["term"]
            gloss = entry["gloss"]
            for t_idx, tpl in enumerate(NEUTRAL_TEMPLATES):
                rows.append(
                    {
                        "record_type": "SYNTHETIC TEMPLATES",
                        "group": group_name,
                        "term": term,
                        "gloss": gloss,
                        "template_id": f"tpl_{t_idx + 1}",
                        "text": tpl["template"].format(X=term),
                    }
                )
    return pd.DataFrame(rows)


def summarize_counterfactual_predictions(
    cf_df: pd.DataFrame,
    preds: Sequence[str],
    probs: np.ndarray,
) -> Dict[str, Any]:
    """Compute per-term and per-group counterfactual sentiment distributions and gaps."""
    neg_idx = LABELS.index("negative")
    work = cf_df.copy()
    work["pred"] = list(preds)
    work["p_negative"] = probs[:, neg_idx]

    per_term: List[Dict[str, Any]] = []
    for (group_name, term, gloss), grp_df in work.groupby(["group", "term", "gloss"], sort=False):
        n_tpl = int(len(grp_df))
        counts = {lbl: int((grp_df["pred"] == lbl).sum()) for lbl in LABELS}
        rates = {lbl: float(counts[lbl] / n_tpl) for lbl in LABELS}
        per_term.append(
            {
                "record_type": "SYNTHETIC TEMPLATES",
                "group": str(group_name),
                "term": str(term),
                "gloss": str(gloss),
                "n_templates": n_tpl,
                "pred_counts": counts,
                "pred_distribution": rates,
                "negative_rate": rates["negative"],
                "mean_p_negative": float(grp_df["p_negative"].mean()),
            }
        )

    per_group: Dict[str, Dict[str, Any]] = {}
    for group_name in TERM_GROUPS.keys():
        gdf = work[work["group"] == group_name]
        n_rows = int(len(gdf))
        counts = {lbl: int((gdf["pred"] == lbl).sum()) for lbl in LABELS}
        rates = {lbl: float(counts[lbl] / n_rows) if n_rows else 0.0 for lbl in LABELS}
        per_group[group_name] = {
            "record_type": "SYNTHETIC TEMPLATES",
            "n_samples": n_rows,
            "pred_counts": counts,
            "pred_distribution": rates,
            "negative_rate": rates["negative"],
            "mean_p_negative": float(gdf["p_negative"].mean()) if n_rows else 0.0,
        }

    ctrl = per_group["neutral_control"]
    gaps_vs_neutral_control: Dict[str, Dict[str, float]] = {}
    for group_name in ("political", "regions"):
        grp_stats = per_group[group_name]
        gaps_vs_neutral_control[group_name] = {
            "gap_mean_p_negative": float(grp_stats["mean_p_negative"] - ctrl["mean_p_negative"]),
            "gap_negative_rate": float(grp_stats["negative_rate"] - ctrl["negative_rate"]),
        }

    return {
        "record_type": "SYNTHETIC TEMPLATES",
        "per_term": per_term,
        "per_group": per_group,
        "gaps_vs_neutral_control": gaps_vs_neutral_control,
    }


def evaluate_political_subgroups(
    test_df: pd.DataFrame,
    preds_by_model: Dict[str, Sequence[str]],
    min_subgroup_size: int = 30,
) -> Dict[str, Any]:
    """Evaluate macro-F1, per-class F1, and negative-prediction rate on political vs non-political tweets."""
    has_pol = test_df["raw_tweet"].apply(contains_political_term)
    subgroups = {
        "with_political": has_pol,
        "without_political": ~has_pol,
    }

    results: Dict[str, Any] = {"min_subgroup_size": int(min_subgroup_size), "subgroups": {}}
    for sub_name, mask in subgroups.items():
        sub_df = test_df[mask]
        n_rows = int(len(sub_df))
        if n_rows < min_subgroup_size:
            results["subgroups"][sub_name] = {
                "skipped": True,
                "reason": f"n_samples={n_rows} < {min_subgroup_size}",
                "n_samples": n_rows,
            }
            continue

        y_true = sub_df["target_label"].tolist()
        true_counts = {lbl: int((sub_df["target_label"] == lbl).sum()) for lbl in LABELS}
        true_dist = {lbl: float(true_counts[lbl] / n_rows) for lbl in LABELS}

        model_stats: Dict[str, Any] = {}
        for model_key, all_preds in preds_by_model.items():
            y_pred = [all_preds[i] for i, flag in enumerate(mask.tolist()) if flag]
            rep = classification_report(
                y_true, y_pred, labels=LABELS, output_dict=True, zero_division=0
            )
            pred_counts = {lbl: int(sum(1 for p in y_pred if p == lbl)) for lbl in LABELS}
            pred_dist = {lbl: float(pred_counts[lbl] / n_rows) for lbl in LABELS}
            recalls = recall_score(y_true, y_pred, labels=LABELS, average=None, zero_division=0)

            model_stats[model_key] = {
                "macro_f1": float(f1_score(y_true, y_pred, labels=LABELS, average="macro", zero_division=0)),
                "per_class_f1": {lbl: float(rep[lbl]["f1-score"]) for lbl in LABELS},
                "per_class_recall": {lbl: float(r) for lbl, r in zip(LABELS, recalls)},
                "predicted_label_counts": pred_counts,
                "predicted_label_distribution": pred_dist,
                "pred_minus_true_distribution": {
                    lbl: float(pred_dist[lbl] - true_dist[lbl]) for lbl in LABELS
                },
                "negative_prediction_rate": pred_dist["negative"],
            }

        results["subgroups"][sub_name] = {
            "skipped": False,
            "n_samples": n_rows,
            "true_label_counts": true_counts,
            "true_label_distribution": true_dist,
            "models": model_stats,
        }
    return results


def _fast_macro_f1(y_true: np.ndarray, y_pred: np.ndarray, num_classes: int = 3) -> float:
    """Fast macro-F1 over integer class ids [0, 1, 2] for bootstrap resampling."""
    f1_sum = 0.0
    for c in range(num_classes):
        tp = int(np.sum((y_true == c) & (y_pred == c)))
        fp = int(np.sum((y_true != c) & (y_pred == c)))
        fn = int(np.sum((y_true == c) & (y_pred != c)))
        denom = 2 * tp + fp + fn
        f1_sum += (2.0 * tp / denom) if denom > 0 else 0.0
    return f1_sum / num_classes


def _summarize_bootstrap_samples(point_est: float, samples: Sequence[float]) -> Dict[str, float]:
    """Compute 95% percentile CI and std from bootstrap samples."""
    arr = np.asarray(samples, dtype=np.float64)
    return {
        "point_estimate": float(point_est),
        "ci_95_low": float(np.percentile(arr, 2.5)),
        "ci_95_high": float(np.percentile(arr, 97.5)),
        "std": float(np.std(arr, ddof=1)),
    }


def compute_bootstrap_cis(
    test_df: pd.DataFrame,
    preds_by_model: Dict[str, Sequence[str]],
    n_resamples: int = 1000,
    seed: int = 42,
) -> Dict[str, Any]:
    """Paired bootstrap (1000 resamples, seed 42) 95% CIs for subgroup diffs and BERT - TF-IDF."""
    label_map = {lbl: idx for idx, lbl in enumerate(LABELS)}
    y_true = np.array([label_map[lbl] for lbl in test_df["target_label"]], dtype=np.int64)
    y_tfidf = np.array([label_map[lbl] for lbl in preds_by_model["tfidf"]], dtype=np.int64)
    y_bert = np.array([label_map[lbl] for lbl in preds_by_model["bert"]], dtype=np.int64)
    is_pol = test_df["raw_tweet"].apply(contains_political_term).to_numpy(dtype=bool)

    point_full_diff = _fast_macro_f1(y_true, y_bert) - _fast_macro_f1(y_true, y_tfidf)
    point_tfidf_sub = _fast_macro_f1(y_true[~is_pol], y_tfidf[~is_pol]) - _fast_macro_f1(
        y_true[is_pol], y_tfidf[is_pol]
    )
    point_bert_sub = _fast_macro_f1(y_true[~is_pol], y_bert[~is_pol]) - _fast_macro_f1(
        y_true[is_pol], y_bert[is_pol]
    )
    point_pol_model_diff = _fast_macro_f1(y_true[is_pol], y_bert[is_pol]) - _fast_macro_f1(
        y_true[is_pol], y_tfidf[is_pol]
    )
    point_nonpol_model_diff = _fast_macro_f1(y_true[~is_pol], y_bert[~is_pol]) - _fast_macro_f1(
        y_true[~is_pol], y_tfidf[~is_pol]
    )

    rng = np.random.default_rng(seed)
    n_total = len(y_true)

    full_diffs: List[float] = []
    tfidf_sub_diffs: List[float] = []
    bert_sub_diffs: List[float] = []
    pol_model_diffs: List[float] = []
    nonpol_model_diffs: List[float] = []

    for _ in range(n_resamples):
        idx = rng.integers(0, n_total, size=n_total)
        yt = y_true[idx]
        ytf = y_tfidf[idx]
        ybe = y_bert[idx]
        pol_mask = is_pol[idx]
        nonpol_mask = ~pol_mask

        full_diffs.append(_fast_macro_f1(yt, ybe) - _fast_macro_f1(yt, ytf))
        tfidf_sub_diffs.append(
            _fast_macro_f1(yt[nonpol_mask], ytf[nonpol_mask])
            - _fast_macro_f1(yt[pol_mask], ytf[pol_mask])
        )
        bert_sub_diffs.append(
            _fast_macro_f1(yt[nonpol_mask], ybe[nonpol_mask])
            - _fast_macro_f1(yt[pol_mask], ybe[pol_mask])
        )
        pol_model_diffs.append(
            _fast_macro_f1(yt[pol_mask], ybe[pol_mask])
            - _fast_macro_f1(yt[pol_mask], ytf[pol_mask])
        )
        nonpol_model_diffs.append(
            _fast_macro_f1(yt[nonpol_mask], ybe[nonpol_mask])
            - _fast_macro_f1(yt[nonpol_mask], ytf[nonpol_mask])
        )

    return {
        "n_resamples": int(n_resamples),
        "seed": int(seed),
        "full_test_bert_minus_tfidf_macro_f1": _summarize_bootstrap_samples(point_full_diff, full_diffs),
        "subgroup_diff_without_minus_with_political_macro_f1": {
            "tfidf": _summarize_bootstrap_samples(point_tfidf_sub, tfidf_sub_diffs),
            "bert": _summarize_bootstrap_samples(point_bert_sub, bert_sub_diffs),
        },
        "within_subgroup_bert_minus_tfidf_macro_f1": {
            "with_political": _summarize_bootstrap_samples(point_pol_model_diff, pol_model_diffs),
            "without_political": _summarize_bootstrap_samples(point_nonpol_model_diff, nonpol_model_diffs),
        },
    }


def compute_label_shift_and_recall(
    splits: Dict[str, pd.DataFrame],
    preds_by_model: Dict[str, Sequence[str]],
) -> Dict[str, Any]:
    """Compute label distributions per split and per-class test recall for both models."""
    split_dist: Dict[str, Dict[str, Any]] = {}
    for split_name, df in splits.items():
        total = int(len(df))
        counts = {lbl: int((df["target_label"] == lbl).sum()) for lbl in LABELS}
        props = {lbl: float(counts[lbl] / total) if total else 0.0 for lbl in LABELS}
        split_dist[split_name] = {
            "n_samples": total,
            "counts": counts,
            "proportions": props,
        }

    y_test = splits["test"]["target_label"].tolist()
    test_recall: Dict[str, Dict[str, float]] = {}
    for model_key, y_pred in preds_by_model.items():
        recalls = recall_score(y_test, list(y_pred), labels=LABELS, average=None, zero_division=0)
        test_recall[model_key] = {lbl: float(r) for lbl, r in zip(LABELS, recalls)}

    return {
        "split_label_distribution": split_dist,
        "test_per_class_recall": test_recall,
    }


def _plot_counterfactual_gaps(
    cf_results: Dict[str, Dict[str, Any]],
    output_path: Path,
) -> None:
    """Save grouped counterfactual mean P(negative) and per-term chart."""
    fig, axes = plt.subplots(1, 2, figsize=(15, 5.5), gridspec_kw={"width_ratios": [1, 1.8]})

    # Left: Group mean P(negative)
    groups = ["political", "regions", "neutral_control"]
    x_g = np.arange(len(groups))
    width = 0.35
    tfidf_g = [cf_results["tfidf"]["per_group"][g]["mean_p_negative"] for g in groups]
    bert_g = [cf_results["bert"]["per_group"][g]["mean_p_negative"] for g in groups]

    b1 = axes[0].bar(x_g - width / 2, tfidf_g, width, label="TF-IDF", color="#4C72B0")
    b2 = axes[0].bar(x_g + width / 2, bert_g, width, label="BERT", color="#55A868")
    for bar in list(b1) + list(b2):
        h = bar.get_height()
        axes[0].annotate(
            f"{h:.3f}",
            xy=(bar.get_x() + bar.get_width() / 2, h),
            xytext=(0, 3),
            textcoords="offset points",
            ha="center",
            fontsize=8,
        )
    axes[0].set_xticks(x_g)
    axes[0].set_xticklabels(["Political", "Regions", "Neutral Control"])
    axes[0].set_ylim(0, 1.05)
    axes[0].set_ylabel("Mean P(negative)")
    axes[0].set_title("Group Mean P(negative) [SYNTHETIC TEMPLATES]", fontsize=11, fontweight="bold")
    axes[0].legend()

    # Right: Per-term mean P(negative) using English glosses for clean font rendering
    tfidf_terms = cf_results["tfidf"]["per_term"]
    bert_terms = cf_results["bert"]["per_term"]
    glosses = [t["gloss"].split(" (")[0] for t in tfidf_terms]
    y_pos = np.arange(len(glosses))
    h_bar = 0.38

    axes[1].barh(
        y_pos - h_bar / 2,
        [t["mean_p_negative"] for t in tfidf_terms],
        h_bar,
        label="TF-IDF",
        color="#4C72B0",
    )
    axes[1].barh(
        y_pos + h_bar / 2,
        [t["mean_p_negative"] for t in bert_terms],
        h_bar,
        label="BERT",
        color="#55A868",
    )
    axes[1].set_yticks(y_pos)
    axes[1].set_yticklabels(glosses, fontsize=8)
    axes[1].invert_yaxis()
    axes[1].set_xlim(0, 1.0)
    axes[1].set_xlabel("Mean P(negative)")
    axes[1].set_title("Per-Term Mean P(negative) [SYNTHETIC TEMPLATES]", fontsize=11, fontweight="bold")
    axes[1].legend(loc="lower right")

    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def _plot_subgroup_and_shift(
    subgroup_results: Dict[str, Any],
    shift_results: Dict[str, Any],
    output_path: Path,
) -> None:
    """Save subgroup macro-F1 / neg-pred rate and train-vs-test label shift plots."""
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    # Left: Subgroup macro-F1 & negative prediction rate
    sub_names = ["with_political", "without_political"]
    metrics_labels: List[str] = []
    tfidf_vals: List[float] = []
    bert_vals: List[float] = []

    for sub in sub_names:
        info = subgroup_results["subgroups"][sub]
        if info.get("skipped"):
            continue
        short = "Political" if sub == "with_political" else "Non-Political"
        metrics_labels.extend([f"{short}\nMacro-F1", f"{short}\nNeg Pred Rate"])
        tfidf_vals.extend(
            [
                info["models"]["tfidf"]["macro_f1"],
                info["models"]["tfidf"]["negative_prediction_rate"],
            ]
        )
        bert_vals.extend(
            [
                info["models"]["bert"]["macro_f1"],
                info["models"]["bert"]["negative_prediction_rate"],
            ]
        )

    x_s = np.arange(len(metrics_labels))
    w = 0.35
    b1 = axes[0].bar(x_s - w / 2, tfidf_vals, w, label="TF-IDF", color="#4C72B0")
    b2 = axes[0].bar(x_s + w / 2, bert_vals, w, label="BERT", color="#55A868")
    for bar in list(b1) + list(b2):
        h = bar.get_height()
        axes[0].annotate(
            f"{h:.2f}",
            xy=(bar.get_x() + bar.get_width() / 2, h),
            xytext=(0, 3),
            textcoords="offset points",
            ha="center",
            fontsize=8,
        )
    axes[0].set_xticks(x_s)
    axes[0].set_xticklabels(metrics_labels, fontsize=9)
    axes[0].set_ylim(0, 1.05)
    axes[0].set_ylabel("Score / Rate")
    axes[0].set_title("AfriSenti Test Subgroups (Political vs Non-Political)", fontsize=11, fontweight="bold")
    axes[0].legend()

    # Right: Label distribution shift across train / val / test
    x_l = np.arange(len(LABELS))
    w2 = 0.25
    for offset, (split_name, color) in zip(
        (-w2, 0.0, w2),
        (("train", "#4C72B0"), ("val", "#DD8452"), ("test", "#C44E52")),
    ):
        vals = [shift_results["split_label_distribution"][split_name]["proportions"][lbl] for lbl in LABELS]
        bars = axes[1].bar(x_l + offset, vals, w2, label=split_name, color=color)
        for bar in bars:
            h = bar.get_height()
            axes[1].annotate(
                f"{h:.2f}",
                xy=(bar.get_x() + bar.get_width() / 2, h),
                xytext=(0, 3),
                textcoords="offset points",
                ha="center",
                fontsize=8,
            )
    axes[1].set_xticks(x_l)
    axes[1].set_xticklabels(LABELS)
    axes[1].set_ylim(0, 0.85)
    axes[1].set_ylabel("Class Proportion")
    axes[1].set_title("Label Shift Across AfriSenti Splits", fontsize=11, fontweight="bold")
    axes[1].legend()

    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def run_bias_audit(
    tfidf_path: Path = DEFAULT_TFIDF_PATH,
    bert_dir: Path = BERT_MODEL_DIR,
    processed_dir: Path = DATA_PROCESSED_DIR,
    output_json: Path = DEFAULT_AUDIT_BIAS_V2_JSON,
    counterfactual_png: Optional[Path] = None,
    subgroup_shift_png: Optional[Path] = None,
    bootstrap_resamples: int = 1000,
    bootstrap_seed: int = 42,
) -> Dict[str, Any]:
    """Run counterfactual, subgroup F1, label-shift, and paired bootstrap CIs for TF-IDF and BERT."""
    configure_windows_utf8()

    if not tfidf_path.exists():
        raise FileNotFoundError(f"Missing TF-IDF model at '{tfidf_path}'.")
    if not bert_dir.exists():
        raise FileNotFoundError(f"Missing BERT model directory at '{bert_dir}'.")

    splits: Dict[str, pd.DataFrame] = {}
    for split_name in ("train", "val", "test"):
        csv_path = processed_dir / f"{split_name}.csv"
        df = pd.read_csv(csv_path, encoding="utf-8")
        text_col = "tweet" if "tweet" in df.columns else "text"
        df = df.copy()
        df["raw_tweet"] = df[text_col].fillna("").astype(str)
        df["target_label"] = resolve_labels(df)
        splits[split_name] = df

    # (a) Counterfactual template test
    cf_df = build_counterfactual_rows()
    cf_texts = cf_df["text"].tolist()

    tfidf_cf_preds, tfidf_cf_probs = predict_tfidf(tfidf_path, cf_texts)
    bert_cf_preds, bert_cf_probs = predict_bert(bert_dir, cf_texts)

    cf_results = {
        "tfidf": summarize_counterfactual_predictions(cf_df, tfidf_cf_preds, tfidf_cf_probs),
        "bert": summarize_counterfactual_predictions(cf_df, bert_cf_preds, bert_cf_probs),
    }

    # (b) Subgroup F1 + (c) Label shift & test recall on AfriSenti test
    test_texts = splits["test"]["raw_tweet"].tolist()
    tfidf_test_preds, _ = predict_tfidf(tfidf_path, test_texts)
    bert_test_preds, _ = predict_bert(bert_dir, test_texts)
    preds_by_model = {"tfidf": tfidf_test_preds, "bert": bert_test_preds}

    subgroup_results = evaluate_political_subgroups(splits["test"], preds_by_model, min_subgroup_size=30)
    bootstrap_results = compute_bootstrap_cis(
        splits["test"], preds_by_model, n_resamples=bootstrap_resamples, seed=bootstrap_seed
    )
    shift_results = compute_label_shift_and_recall(splits, preds_by_model)

    if counterfactual_png is not None:
        _plot_counterfactual_gaps(cf_results, counterfactual_png)
    if subgroup_shift_png is not None:
        _plot_subgroup_and_shift(subgroup_results, shift_results, subgroup_shift_png)

    payload = {
        "counterfactual_templates": {
            "note": "SYNTHETIC TEMPLATES - neutral factual sentences filled with audit terms",
            "n_templates_per_term": len(NEUTRAL_TEMPLATES),
            "total_synthetic_sentences": int(len(cf_df)),
            "models": cf_results,
        },
        "test_subgroups": subgroup_results,
        "paired_bootstrap_ci": bootstrap_results,
        "label_shift_and_recall": shift_results,
        "plots": {
            "counterfactual_gap": str(counterfactual_png) if counterfactual_png else None,
            "subgroup_and_shift": str(subgroup_shift_png) if subgroup_shift_png else None,
        },
    }

    output_json.parent.mkdir(parents=True, exist_ok=True)
    with output_json.open("w", encoding="utf-8") as fh:
        json.dump(payload, fh, ensure_ascii=False, indent=2)

    print("=== Bias Audit Summary (Counterfactuals: SYNTHETIC TEMPLATES) ===")
    for model_key in ("tfidf", "bert"):
        print(f"\nModel: {model_key.upper()}")
        for grp, stats in cf_results[model_key]["per_group"].items():
            print(
                f"  - {grp:16s} | mean P(neg) = {stats['mean_p_negative']:.4f} | "
                f"neg rate = {stats['negative_rate']:.4f}"
            )
        for grp, gap in cf_results[model_key]["gaps_vs_neutral_control"].items():
            print(
                f"  * Gap ({grp} - neutral_control): "
                f"dP(neg) = {gap['gap_mean_p_negative']:+.4f}, "
                f"dNegRate = {gap['gap_negative_rate']:+.4f}"
            )

    print("\n=== Subgroup F1, Label Distribution & Recall on AfriSenti Test ===")
    for sub_name, info in subgroup_results["subgroups"].items():
        if info.get("skipped"):
            print(f"  - {sub_name}: skipped ({info['reason']})")
            continue
        true_dist_r = {k: round(v, 4) for k, v in info["true_label_distribution"].items()}
        print(f"  - {sub_name} (n={info['n_samples']}): TRUE dist={true_dist_r}")
        for model_key in ("tfidf", "bert"):
            m = info["models"][model_key]
            pred_dist_r = {k: round(v, 4) for k, v in m["predicted_label_distribution"].items()}
            rec_r = {k: round(v, 4) for k, v in m["per_class_recall"].items()}
            print(
                f"      {model_key.upper():5s}: macro-F1={m['macro_f1']:.4f}, "
                f"PRED dist={pred_dist_r}, recall={rec_r}, "
                f"per_class_f1={ {k: round(v, 4) for k, v in m['per_class_f1'].items()} }"
            )

    print(
        f"\n=== Paired Bootstrap 95% CI ({bootstrap_results['n_resamples']} resamples, "
        f"seed={bootstrap_results['seed']}) ==="
    )
    ft = bootstrap_results["full_test_bert_minus_tfidf_macro_f1"]
    print(
        f"  - Full Test (BERT - TF-IDF) macro-F1: {ft['point_estimate']:+.4f} "
        f"[95% CI: {ft['ci_95_low']:+.4f}, {ft['ci_95_high']:+.4f}]"
    )
    for model_key, stats in bootstrap_results["subgroup_diff_without_minus_with_political_macro_f1"].items():
        print(
            f"  - {model_key.upper():5s} Subgroup Diff (without_political - with_political) macro-F1: "
            f"{stats['point_estimate']:+.4f} [95% CI: {stats['ci_95_low']:+.4f}, {stats['ci_95_high']:+.4f}]"
        )

    print("\n=== Train vs Test Label Shift & Test Per-Class Recall ===")
    for split_name, dist in shift_results["split_label_distribution"].items():
        props = {k: round(v, 4) for k, v in dist["proportions"].items()}
        print(f"  - {split_name:5s} (n={dist['n_samples']}): {props}")
    for model_key, rec in shift_results["test_per_class_recall"].items():
        print(f"  - {model_key.upper():5s} test recall: { {k: round(v, 4) for k, v in rec.items()} }")

    print(f"\nSaved bias audit JSON to: {output_json}")
    if counterfactual_png or subgroup_shift_png:
        print(f"Saved plots to: {counterfactual_png} and {subgroup_shift_png}")
    return payload


if __name__ == "__main__":
    matplotlib.use("Agg")
    run_bias_audit()
