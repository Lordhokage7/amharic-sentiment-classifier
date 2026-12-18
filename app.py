from __future__ import annotations

import sys
from pathlib import Path
from typing import Dict, Tuple

import gradio as gr
import joblib
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import BERT_MODEL_DIR, ID_TO_LABEL, LABELS, MAX_LEN, MODELS_DIR
from src.preprocess import clean_text, configure_windows_utf8

configure_windows_utf8()

TFIDF_MODEL_PATH = MODELS_DIR / "tfidf_lr.joblib"

BW_BLUE_THEME = gr.themes.Monochrome().set(
    body_background_fill="#ffffff",
    body_background_fill_dark="#ffffff",
    background_fill_primary="#ffffff",
    background_fill_primary_dark="#ffffff",
    background_fill_secondary="#ffffff",
    background_fill_secondary_dark="#ffffff",
    block_background_fill="#ffffff",
    block_background_fill_dark="#ffffff",
    block_border_color="#111111",
    block_border_color_dark="#111111",
    block_label_background_fill="#ffffff",
    block_label_background_fill_dark="#ffffff",
    block_label_border_color="#111111",
    block_label_border_color_dark="#111111",
    block_label_text_color="#000000",
    block_label_text_color_dark="#000000",
    block_title_background_fill="#ffffff",
    block_title_background_fill_dark="#ffffff",
    block_title_text_color="#000000",
    block_title_text_color_dark="#000000",
    body_text_color="#000000",
    body_text_color_dark="#000000",
    body_text_color_subdued="#333333",
    body_text_color_subdued_dark="#333333",
    input_background_fill="#ffffff",
    input_background_fill_dark="#ffffff",
    input_background_fill_focus="#ffffff",
    input_background_fill_focus_dark="#ffffff",
    input_background_fill_hover="#ffffff",
    input_background_fill_hover_dark="#ffffff",
    input_border_color="#111111",
    input_border_color_dark="#111111",
    input_placeholder_color="#555555",
    input_placeholder_color_dark="#555555",
    panel_background_fill="#ffffff",
    panel_background_fill_dark="#ffffff",
    table_even_background_fill="#ffffff",
    table_even_background_fill_dark="#ffffff",
    table_odd_background_fill="#f7f7f7",
    table_odd_background_fill_dark="#f7f7f7",
    stat_background_fill="#2563eb",
    stat_background_fill_dark="#2563eb",
    button_primary_background_fill="#2563eb",
    button_primary_background_fill_dark="#2563eb",
    button_primary_background_fill_hover="#1d4ed8",
    button_primary_background_fill_hover_dark="#1d4ed8",
    button_primary_border_color="#1d4ed8",
    button_primary_border_color_dark="#1d4ed8",
    button_primary_text_color="#ffffff",
    button_primary_text_color_dark="#ffffff",
)

CUSTOM_CSS = """
.gradio-container, body, .dark .gradio-container {
    background-color: #ffffff !important;
    color: #000000 !important;
    --stat-background-fill: #2563eb !important;
}
.gradio-container .bar {
    background: #2563eb !important;
}
.gradio-container textarea,
.gradio-container input,
.gradio-container .block,
.gradio-container [data-testid="block-label"],
.gradio-container label > span {
    background-color: #ffffff !important;
    color: #000000 !important;
}
.gradio-container textarea {
    border: 1px solid #111111 !important;
}
#predict-btn {
    background-color: #2563eb !important;
    border-color: #1d4ed8 !important;
    color: #ffffff !important;
}
#predict-btn:hover {
    background-color: #1d4ed8 !important;
}
"""

FORCE_LIGHT_JS = "() => { document.body.classList.remove('dark'); document.documentElement.classList.remove('dark'); }"

# 5 short, @user-free real examples from data/processed/test.csv
EXAMPLES = [
    ["እግዚአብሔር የተመሰገነ ይሁን ኢትዮጵያ አሸነፈች ። እንኳን ደስአለኝ ።"],
    ["ኢትዮጵያ ታሸንፋለች የእውነት አምላክ ከኢትዮጵያ ጋር ነው!!"],
    ["በወቅታዊ የኢትዮጵያ ጉዳይ ላይ አሁን በዩቱብ በቀጥታ ገብቻለሁ። ይከታተሉ። ጉዳያችን ወቅታዊ ጉዳይ አማርኛ"],
    ["መጨረሻ የምልህ እስቲ ፍትህ የሚለውን ቃል አስበው።"],
    ["ርሃብ እንደዚህ የሚያስጨፍር ከሆነ ሁላችንም ደጋግሞ ይራበን ያሰኛል።"],
]


def _load_models() -> Tuple[object, AutoTokenizer, AutoModelForSequenceClassification, torch.device, list[int]]:
    """Load TF-IDF pipeline and fine-tuned BERT model once at startup."""
    if not TFIDF_MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Missing TF-IDF model at '{TFIDF_MODEL_PATH}'. Run 'python src/baseline.py' first."
        )
    if not BERT_MODEL_DIR.exists():
        raise FileNotFoundError(
            f"Missing BERT model directory at '{BERT_MODEL_DIR}'. Run 'python src/bert_train.py' first."
        )

    tfidf_model = joblib.load(TFIDF_MODEL_PATH)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = AutoTokenizer.from_pretrained(str(BERT_MODEL_DIR))
    bert_model = AutoModelForSequenceClassification.from_pretrained(str(BERT_MODEL_DIR))
    bert_model.to(device)
    bert_model.eval()

    id2label = getattr(bert_model.config, "id2label", None) or ID_TO_LABEL
    idx_by_label = {str(name).strip().lower(): int(idx) for idx, name in id2label.items()}
    if all(lbl in idx_by_label for lbl in LABELS):
        bert_col_indices = [idx_by_label[lbl] for lbl in LABELS]
    else:
        bert_col_indices = [0, 1, 2]

    return tfidf_model, tokenizer, bert_model, device, bert_col_indices


TFIDF_MODEL, BERT_TOKENIZER, BERT_MODEL, DEVICE, BERT_COL_INDICES = _load_models()


def predict_sentiment(raw_text: str) -> Tuple[Dict[str, float], Dict[str, float]]:
    """Clean input text and return class probabilities for TF-IDF and BERT without storing inputs."""
    cleaned = clean_text(raw_text)
    if not cleaned:
        empty = {lbl: 0.0 for lbl in LABELS}
        return empty, empty

    # TF-IDF + Logistic Regression prediction
    tfidf_probs_raw = TFIDF_MODEL.predict_proba([cleaned])[0]
    tfidf_classes = [str(c) for c in TFIDF_MODEL.named_steps["clf"].classes_]
    tfidf_scores = {
        lbl: float(tfidf_probs_raw[tfidf_classes.index(lbl)]) for lbl in LABELS
    }

    # Fine-tuned BERT prediction
    enc = BERT_TOKENIZER(
        [cleaned],
        truncation=True,
        max_length=MAX_LEN,
        padding=True,
        return_tensors="pt",
    )
    enc = {k: v.to(DEVICE) for k, v in enc.items()}
    with torch.no_grad():
        logits = BERT_MODEL(**enc).logits
        bert_probs_raw = torch.softmax(logits, dim=-1).cpu().numpy()[0]

    bert_scores = {
        lbl: float(bert_probs_raw[col_idx]) for lbl, col_idx in zip(LABELS, BERT_COL_INDICES)
    }
    return tfidf_scores, bert_scores


def build_demo() -> gr.Blocks:
    """Construct the Gradio interface without input logging or history storage."""
    with gr.Blocks(title="Amharic Sentiment Analysis Demo", analytics_enabled=False) as demo:
        gr.Markdown("# Amharic Sentiment Analysis Demo (TF-IDF vs. Afro-XLMR BERT)")

        text_input = gr.Textbox(
            label="Amharic Text (Ge'ez script)",
            placeholder="አማርኛ ጽሑፍ እዚህ ያስገቡ...",
            lines=3,
        )
        predict_btn = gr.Button("Predict", variant="primary", elem_id="predict-btn")

        with gr.Row():
            tfidf_output = gr.Label(num_top_classes=3, label="TF-IDF + Logistic Regression")
            bert_output = gr.Label(num_top_classes=3, label="Fine-Tuned BERT (Afro-XLMR)")

        gr.Markdown(
            "**Note:** Trained on AfriSenti tweets; weaker on neutral text and other platforms."
        )

        gr.Examples(
            examples=EXAMPLES,
            inputs=text_input,
            label="Example Inputs (from AfriSenti test set)",
        )

        predict_btn.click(
            fn=predict_sentiment,
            inputs=text_input,
            outputs=[tfidf_output, bert_output],
            api_name=False,
        )
        text_input.submit(
            fn=predict_sentiment,
            inputs=text_input,
            outputs=[tfidf_output, bert_output],
            api_name=False,
        )

    return demo


if __name__ == "__main__":
    app = build_demo()
    app.launch(run_history=False, theme=BW_BLUE_THEME, css=CUSTOM_CSS, js=FORCE_LIGHT_JS)
