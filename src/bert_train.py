from __future__ import annotations

import inspect
import json
import random
import shutil
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import torch
import torch.nn as nn
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)
from torch.utils.data import Dataset
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    DataCollatorWithPadding,
    EarlyStoppingCallback,
    Trainer,
    TrainingArguments,
    set_seed,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.audit_terms import mask_political_entities
from src.baseline import resolve_labels
from src.config import (
    BERT_MODEL_DIR,
    DATA_PROCESSED_DIR,
    FALLBACK_MODEL,
    ID_TO_LABEL,
    LABEL_TO_ID,
    LABELS,
    RESULTS_DIR,
    build_arg_parser,
    resolve_model_name,
)
from src.preprocess import configure_windows_utf8, preprocess_texts


class SentimentDataset(Dataset):
    """PyTorch Dataset wrapping Hugging Face tokenized encodings and integer labels."""

    def __init__(self, encodings: Dict[str, List[List[int]]], labels: Sequence[int]) -> None:
        self.encodings = encodings
        self.labels = [int(lbl) for lbl in labels]

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        item = {key: val[idx] for key, val in self.encodings.items()}
        item["labels"] = self.labels[idx]
        return item


class WeightedTrainer(Trainer):
    """Hugging Face Trainer using inverse-frequency class weights in CrossEntropyLoss."""

    def __init__(self, class_weights: Sequence[float], *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.class_weights = torch.tensor(list(class_weights), dtype=torch.float32)

    def compute_loss(
        self,
        model: nn.Module,
        inputs: Dict[str, Any],
        return_outputs: bool = False,
        num_items_in_batch: Optional[int] = None,
    ) -> Any:
        labels = inputs.get("labels")
        model_inputs = {k: v for k, v in inputs.items() if k != "labels"}
        outputs = model(**model_inputs)
        logits = outputs.get("logits")
        loss_fct = nn.CrossEntropyLoss(weight=self.class_weights.to(logits.device))
        loss = loss_fct(logits.view(-1, model.config.num_labels), labels.view(-1))
        return (loss, outputs) if return_outputs else loss


def set_all_seeds(seed: int) -> None:
    """Fix Python, NumPy, PyTorch, and Transformers random seeds."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    set_seed(seed)


def compute_balanced_class_weights(label_ids: Sequence[int], num_classes: int = 3) -> List[float]:
    """Compute balanced inverse-frequency weights ordered by class id [0..num_classes-1]."""
    arr = np.asarray(label_ids, dtype=np.int64)
    counts = np.bincount(arr, minlength=num_classes)
    total = float(len(arr))
    weights = [total / (num_classes * max(int(cnt), 1)) for cnt in counts]
    return [float(w) for w in weights]


def load_processed_splits(
    processed_dir: Path = DATA_PROCESSED_DIR,
    mask_entities: bool = False,
) -> Dict[str, pd.DataFrame]:
    """Load train/val/test CSV splits, optionally mask political entities, clean text, and encode ids."""
    splits: Dict[str, pd.DataFrame] = {}
    for split_name in ("train", "val", "test"):
        csv_path = processed_dir / f"{split_name}.csv"
        if not csv_path.exists():
            raise FileNotFoundError(
                f"Missing split CSV at '{csv_path}'. Run 'python src/data_loader.py' first."
            )
        df = pd.read_csv(csv_path, encoding="utf-8")
        text_col = "tweet" if "tweet" in df.columns else "text"
        if text_col not in df.columns:
            raise ValueError(f"Expected 'tweet' or 'text' column in {csv_path}.")
        df = df.copy()
        df["raw_tweet"] = df[text_col].fillna("").astype(str)
        source_texts = (
            [mask_political_entities(t) for t in df["raw_tweet"]]
            if mask_entities
            else df["raw_tweet"].tolist()
        )
        df["clean_text"] = preprocess_texts(source_texts)
        df["target_label"] = resolve_labels(df)
        df["label_id"] = df["target_label"].map(LABEL_TO_ID)
        if df["label_id"].isna().any():
            bad = df[df["label_id"].isna()]["target_label"].unique().tolist()
            raise ValueError(f"Unexpected labels in {csv_path}: {bad}")
        df["label_id"] = df["label_id"].astype(int)
        splits[split_name] = df
    return splits


def compute_hf_metrics(eval_pred: Tuple[np.ndarray, np.ndarray]) -> Dict[str, float]:
    """Compute macro_f1, weighted_f1, and accuracy for Hugging Face Trainer evaluation."""
    logits, label_ids = eval_pred
    preds = np.argmax(logits, axis=-1)
    return {
        "accuracy": float(accuracy_score(label_ids, preds)),
        "macro_f1": float(f1_score(label_ids, preds, labels=[0, 1, 2], average="macro", zero_division=0)),
        "weighted_f1": float(
            f1_score(label_ids, preds, labels=[0, 1, 2], average="weighted", zero_division=0)
        ),
    }


def evaluate_predictions(
    logits: np.ndarray,
    true_ids: Sequence[int],
) -> Tuple[Dict[str, Any], np.ndarray, np.ndarray]:
    """Build metrics dictionary matching results/tfidf_metrics.json schema."""
    probs = torch.softmax(torch.tensor(logits, dtype=torch.float32), dim=-1).numpy()
    pred_ids = np.argmax(logits, axis=-1)

    y_true = [ID_TO_LABEL[int(idx)] for idx in true_ids]
    y_pred = [ID_TO_LABEL[int(idx)] for idx in pred_ids]

    report_dict = classification_report(
        y_true,
        y_pred,
        labels=LABELS,
        output_dict=True,
        zero_division=0,
    )
    report_text = classification_report(
        y_true,
        y_pred,
        labels=LABELS,
        digits=4,
        zero_division=0,
    )
    cm = confusion_matrix(y_true, y_pred, labels=LABELS)

    per_class = {
        lbl: {
            "precision": float(report_dict[lbl]["precision"]),
            "recall": float(report_dict[lbl]["recall"]),
            "f1": float(report_dict[lbl]["f1-score"]),
            "support": int(report_dict[lbl]["support"]),
        }
        for lbl in LABELS
    }

    metrics = {
        "n_samples": int(len(y_true)),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, labels=LABELS, average="macro", zero_division=0)),
        "weighted_f1": float(f1_score(y_true, y_pred, labels=LABELS, average="weighted", zero_division=0)),
        "per_class": per_class,
        "confusion_matrix": cm.tolist(),
        "classification_report_text": report_text,
    }
    return metrics, pred_ids, probs


def plot_bert_confusion_matrices(
    val_cm: Sequence[Sequence[int]],
    test_cm: Sequence[Sequence[int]],
    model_name: str,
    output_path: Path,
) -> None:
    """Save side-by-side validation and test confusion matrix PNG."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    for ax, cm_data, title in (
        (axes[0], np.asarray(val_cm), "Validation Confusion Matrix"),
        (axes[1], np.asarray(test_cm), "Test Confusion Matrix"),
    ):
        sns.heatmap(
            cm_data,
            annot=True,
            fmt="d",
            cmap="Greens",
            xticklabels=LABELS,
            yticklabels=LABELS,
            cbar=False,
            ax=ax,
        )
        ax.set_title(title, fontsize=12, fontweight="bold")
        ax.set_xlabel("Predicted Label")
        ax.set_ylabel("True Label")

    fig.suptitle(f"BERT Fine-Tuned ({model_name})", fontsize=13, y=1.02)
    fig.tight_layout()

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def train_and_evaluate_bert(
    model_name: str,
    epochs: int = 4,
    max_len: int = 128,
    batch_size: int = 16,
    lr: float = 2e-5,
    weight_decay: float = 0.01,
    seed: int = 42,
    allow_cpu: bool = False,
    mask_entities: bool = False,
    processed_dir: Path = DATA_PROCESSED_DIR,
    model_dir: Optional[Path] = None,
    results_dir: Path = RESULTS_DIR,
) -> Dict[str, Any]:
    """Fine-tune BERT with class-weighted loss & early stopping, then evaluate and save artifacts."""
    configure_windows_utf8()

    if model_dir is None:
        model_dir = (BERT_MODEL_DIR.parent / "bert_masked") if mask_entities else BERT_MODEL_DIR
    artifact_prefix = "bert_masked" if mask_entities else "bert"

    has_cuda = torch.cuda.is_available()
    if not has_cuda and not allow_cpu:
        print(
            "WARNING: CUDA GPU is not available (torch.cuda.is_available() == False).\n"
            "Fine-tuning a transformer on CPU is very slow. Stopping.\n"
            "Pass --allow-cpu to override, or use colab_bert.ipynb to train on a GPU."
        )
        raise SystemExit(1)

    if not has_cuda and allow_cpu:
        print("WARNING: Running BERT fine-tuning on CPU (--allow-cpu enabled). fp16 disabled.")

    set_all_seeds(seed)
    use_fp16 = bool(has_cuda)

    splits = load_processed_splits(processed_dir, mask_entities=mask_entities)
    train_df, val_df, test_df = splits["train"], splits["val"], splits["test"]
    print(
        f"Loaded splits -> train: {len(train_df)}, val: {len(val_df)}, test: {len(test_df)}"
    )
    print(f"Model: {model_name} | fallback reference: {FALLBACK_MODEL}")
    print(
        f"Hyperparams: lr={lr}, batch_size={batch_size}, epochs={epochs}, "
        f"max_len={max_len}, weight_decay={weight_decay}, fp16={use_fp16}, seed={seed}"
    )

    class_weights = compute_balanced_class_weights(train_df["label_id"].tolist(), num_classes=len(LABELS))
    class_weight_map = {ID_TO_LABEL[i]: round(w, 4) for i, w in enumerate(class_weights)}
    print(f"Balanced train class weights: {class_weight_map}")

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSequenceClassification.from_pretrained(
        model_name,
        num_labels=len(LABELS),
        id2label=ID_TO_LABEL,
        label2id=LABEL_TO_ID,
    )

    train_enc = tokenizer(train_df["clean_text"].tolist(), truncation=True, max_length=max_len)
    val_enc = tokenizer(val_df["clean_text"].tolist(), truncation=True, max_length=max_len)
    test_enc = tokenizer(test_df["clean_text"].tolist(), truncation=True, max_length=max_len)

    train_dataset = SentimentDataset(train_enc, train_df["label_id"].tolist())
    val_dataset = SentimentDataset(val_enc, val_df["label_id"].tolist())
    test_dataset = SentimentDataset(test_enc, test_df["label_id"].tolist())

    checkpoints_dir = model_dir.parent / "_bert_checkpoints"
    checkpoints_dir.mkdir(parents=True, exist_ok=True)

    ta_params = inspect.signature(TrainingArguments.__init__).parameters
    eval_strategy_key = "eval_strategy" if "eval_strategy" in ta_params else "evaluation_strategy"

    training_kwargs: Dict[str, Any] = {
        "output_dir": str(checkpoints_dir),
        "learning_rate": lr,
        "per_device_train_batch_size": batch_size,
        "per_device_eval_batch_size": batch_size,
        "num_train_epochs": epochs,
        "weight_decay": weight_decay,
        "fp16": use_fp16,
        eval_strategy_key: "epoch",
        "save_strategy": "epoch",
        "load_best_model_at_end": True,
        "metric_for_best_model": "macro_f1",
        "greater_is_better": True,
        "save_total_limit": 2,
        "seed": seed,
        "data_seed": seed,
        "logging_strategy": "epoch",
        "report_to": "none",
    }
    training_args = TrainingArguments(**training_kwargs)

    trainer_params = inspect.signature(Trainer.__init__).parameters
    tokenizer_arg = "processing_class" if "processing_class" in trainer_params else "tokenizer"

    trainer_kwargs: Dict[str, Any] = {
        "class_weights": class_weights,
        "model": model,
        "args": training_args,
        "train_dataset": train_dataset,
        "eval_dataset": val_dataset,
        tokenizer_arg: tokenizer,
        "data_collator": DataCollatorWithPadding(tokenizer=tokenizer),
        "compute_metrics": compute_hf_metrics,
        "callbacks": [EarlyStoppingCallback(early_stopping_patience=2)],
    }
    trainer = WeightedTrainer(**trainer_kwargs)

    print("\nStarting BERT fine-tuning...")
    trainer.train()

    val_output = trainer.predict(val_dataset)
    test_output = trainer.predict(test_dataset)

    val_metrics, _, _ = evaluate_predictions(val_output.predictions, val_df["label_id"].tolist())
    test_metrics, test_pred_ids, test_probs = evaluate_predictions(
        test_output.predictions, test_df["label_id"].tolist()
    )

    print("\n=== Validation Metrics ===")
    print(f"Macro-F1:    {val_metrics['macro_f1']:.4f}")
    print(f"Weighted-F1: {val_metrics['weighted_f1']:.4f}")
    print(f"Accuracy:    {val_metrics['accuracy']:.4f}")
    print(val_metrics["classification_report_text"])

    print("\n=== Test Metrics ===")
    print(f"Macro-F1:    {test_metrics['macro_f1']:.4f}")
    print(f"Weighted-F1: {test_metrics['weighted_f1']:.4f}")
    print(f"Accuracy:    {test_metrics['accuracy']:.4f}")
    print(test_metrics["classification_report_text"])

    # Save best model & tokenizer cleanly to models/bert/
    model_dir.mkdir(parents=True, exist_ok=True)
    trainer.save_model(str(model_dir))
    tokenizer.save_pretrained(str(model_dir))
    print(f"Saved fine-tuned BERT model to: {model_dir}")

    if checkpoints_dir.exists():
        shutil.rmtree(checkpoints_dir, ignore_errors=True)

    results_dir.mkdir(parents=True, exist_ok=True)
    cm_path = results_dir / f"{artifact_prefix}_cm.png"
    plot_bert_confusion_matrices(
        val_metrics["confusion_matrix"],
        test_metrics["confusion_matrix"],
        model_name=f"{model_name}{' [masked]' if mask_entities else ''}",
        output_path=cm_path,
    )
    print(f"Saved confusion matrix plot to: {cm_path}")

    metrics_payload = {
        "model": f"BERT ({model_name}, class-weighted CrossEntropyLoss{', entity-masked' if mask_entities else ''})",
        "labels": LABELS,
        "best_params": {
            "model_name": model_name,
            "max_len": int(max_len),
            "learning_rate": float(lr),
            "batch_size": int(batch_size),
            "max_epochs": int(epochs),
            "weight_decay": float(weight_decay),
            "seed": int(seed),
            "fp16": use_fp16,
            "mask_entities": bool(mask_entities),
            "class_weights": class_weight_map,
        },
        "val": {k: v for k, v in val_metrics.items() if k != "classification_report_text"},
        "test": {k: v for k, v in test_metrics.items() if k != "classification_report_text"},
    }

    metrics_path = results_dir / f"{artifact_prefix}_metrics.json"
    with metrics_path.open("w", encoding="utf-8") as fh:
        json.dump(metrics_payload, fh, ensure_ascii=False, indent=2)
    print(f"Saved metrics JSON to: {metrics_path}")

    preds_df = pd.DataFrame(
        {
            "tweet": test_df["raw_tweet"].tolist(),
            "true": test_df["target_label"].tolist(),
            "pred": [ID_TO_LABEL[int(idx)] for idx in test_pred_ids],
            "probs": [
                json.dumps([round(float(p), 6) for p in row_probs])
                for row_probs in test_probs
            ],
        }
    )
    preds_path = results_dir / f"{artifact_prefix}_test_preds.csv"
    preds_df.to_csv(preds_path, index=False, encoding="utf-8")
    print(f"Saved test predictions to: {preds_path}")

    return metrics_payload


def _parse_args() -> Any:
    parser = build_arg_parser(description="Fine-tune Afro-XLMR / XLM-RoBERTa on Amharic sentiment.")
    parser.add_argument(
        "--allow-cpu",
        action="store_true",
        help="Allow running on CPU when CUDA GPU is unavailable.",
    )
    parser.add_argument(
        "--mask-entities",
        action="store_true",
        help="Mask political entities with <ENTITY> and save to models/bert_masked/ and results/bert_masked_*.",
    )
    args = parser.parse_args()
    args.model = resolve_model_name(args.model)
    return args


if __name__ == "__main__":
    matplotlib.use("Agg")
    cli_args = _parse_args()
    train_and_evaluate_bert(
        model_name=cli_args.model,
        epochs=cli_args.epochs,
        max_len=cli_args.max_len,
        batch_size=cli_args.batch_size,
        lr=cli_args.lr,
        weight_decay=cli_args.weight_decay,
        seed=cli_args.seed,
        allow_cpu=cli_args.allow_cpu,
        mask_entities=cli_args.mask_entities,
    )
