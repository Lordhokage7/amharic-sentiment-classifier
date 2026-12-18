from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict, List, Optional, Sequence

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
MODELS_DIR = PROJECT_ROOT / "models"
BERT_MODEL_DIR = MODELS_DIR / "bert"
RESULTS_DIR = PROJECT_ROOT / "results"

# Default Hugging Face model and fallback
MODEL_NAME: str = "Davlan/afro-xlmr-base"
FALLBACK_MODEL: str = "xlm-roberta-base"

# Tokenization and training defaults
MAX_LEN: int = 128
SEED: int = 42
LEARNING_RATE: float = 2e-5
BATCH_SIZE: int = 16
EPOCHS: int = 4
WEIGHT_DECAY: float = 0.01

# Canonical sentiment label mapping (positive=0, neutral=1, negative=2)
LABELS: List[str] = ["positive", "neutral", "negative"]
LABEL_TO_ID: Dict[str, int] = {
    "positive": 0,
    "neutral": 1,
    "negative": 2,
}
ID_TO_LABEL: Dict[int, str] = {idx: label for label, idx in LABEL_TO_ID.items()}


def resolve_model_name(model_arg: Optional[str] = None) -> str:
    """Resolve CLI model selection, supporting 'fallback' as an alias for FALLBACK_MODEL."""
    if model_arg is None or not str(model_arg).strip():
        return MODEL_NAME
    cleaned = str(model_arg).strip()
    if cleaned.lower() == "fallback":
        return FALLBACK_MODEL
    return cleaned


def build_arg_parser(description: str = "BERT training configuration") -> argparse.ArgumentParser:
    """Create an ArgumentParser with shared model and training configuration options."""
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument(
        "--model",
        type=str,
        default=MODEL_NAME,
        help=(
            f"Hugging Face model name or 'fallback' for '{FALLBACK_MODEL}' "
            f"(default: '{MODEL_NAME}')."
        ),
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=EPOCHS,
        help=f"Maximum number of fine-tuning epochs (default: {EPOCHS}).",
    )
    parser.add_argument(
        "--max-len",
        type=int,
        default=MAX_LEN,
        help=f"Maximum tokenizer sequence length (default: {MAX_LEN}).",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=BATCH_SIZE,
        help=f"Per-device train/eval batch size (default: {BATCH_SIZE}).",
    )
    parser.add_argument(
        "--lr",
        type=float,
        default=LEARNING_RATE,
        help=f"Learning rate (default: {LEARNING_RATE}).",
    )
    parser.add_argument(
        "--weight-decay",
        type=float,
        default=WEIGHT_DECAY,
        help=f"AdamW weight decay (default: {WEIGHT_DECAY}).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=SEED,
        help=f"Random seed (default: {SEED}).",
    )
    return parser


def parse_config_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    """Parse CLI config options and normalize the resolved model name."""
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    args.model = resolve_model_name(args.model)
    return args


if __name__ == "__main__":
    cfg = parse_config_args()
    print(f"MODEL_NAME:    {cfg.model}")
    print(f"FALLBACK:      {FALLBACK_MODEL}")
    print(f"MAX_LEN:       {cfg.max_len}")
    print(f"SEED:          {cfg.seed}")
    print(f"EPOCHS:        {cfg.epochs}")
    print(f"BATCH_SIZE:    {cfg.batch_size}")
    print(f"LEARNING_RATE: {cfg.lr}")
    print(f"WEIGHT_DECAY:  {cfg.weight_decay}")
