# Amharic Sentiment Analysis Capstone

## Overview

This capstone project builds, evaluates, and ethically audits two sentiment analysis models (`positive`, `neutral`, `negative`) for Amharic (Ge'ez script):
1. **Baseline**: TF-IDF (`char_wb` 2-5 + word 1-2) + balanced Logistic Regression (`src/baseline.py`)
2. **Deep Learning**: Fine-tuned Afro-XLMR (`Davlan/afro-xlmr-base`, `src/bert_train.py`)

It also includes a cross-platform evaluation on self-collected Amharic YouTube comments (`src/eval_youtube.py`), bias and privacy audits (`src/audit_bias.py`, `src/audit_privacy.py`), entity-masking mitigation (`src/mitigate.py`), and an interactive Gradio demo (`app.py`).

## Setup

On Windows (PowerShell):

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

## How to Run

1. **Download and process the Amharic AfriSenti splits**:
   ```powershell
   python src/data_loader.py
   ```
2. **Train and evaluate the TF-IDF baseline**:
   ```powershell
   python src/baseline.py
   ```
3. **Fine-tune BERT** (GPU recommended; pass `--allow-cpu` to force CPU):
   ```powershell
   python src/bert_train.py --model Davlan/afro-xlmr-base --epochs 4
   ```
4. **Run the ethical audit and entity-masking mitigation**:
   ```powershell
   python src/audit_bias.py
   python src/audit_privacy.py
   python src/mitigate.py
   ```
5. **Evaluate both models on the self-collected YouTube dataset**:
   ```powershell
   python src/eval_youtube.py
   ```
6. **Run the unit tests and notebooks**:
   ```powershell
   python -m unittest tests/test_lang_filter.py -v
   jupyter notebook notebooks/
   ```

## Run the demo

Launch the interactive Gradio demo (loads both `models/tfidf_lr.joblib` and `models/bert/` side by side without logging or storing inputs):

```powershell
.\.venv\Scripts\Activate.ps1
python app.py
```

Then open the local URL printed in the terminal (by default `http://127.0.0.1:7860`).

## Data Source

- **Data Type**: **Mixed** (Public AfriSenti benchmark + Self-collected YouTube comments)

### Public Dataset (AfriSenti)
- **Dataset**: AfriSenti Amharic subset (`amh`) — `train` (5,984), `val` (1,497), `test` (1,999)
- **Loading snippet**:
  ```python
  from datasets import load_dataset
  dataset = load_dataset("shmuhammad/AfriSenti-twitter-sentiment", "amh")
  ```
- **URL**: https://huggingface.co/datasets/shmuhammad/AfriSenti-twitter-sentiment
- **License**: CC BY 4.0 (Creative Commons Attribution 4.0 International)
- **Citation**:
  ```bibtex
  @inproceedings{muhammad-etal-2023-afrisenti,
      title = "{A}fri{S}enti: A {T}witter Sentiment Analysis Benchmark for African Languages",
      author = "Muhammad, Shamsuddeen Hassan and
        Abdulmumin, Idris and
        Ayele, Abinew Ali and
        Ousidhoum, Nedjma and
        Adelani, David Ifeoluwa and
        Yimam, Seid Muhie and
        Ahmad, Ibrahim Sa{'\'}id and
        Beloucif, Meriem and
        Mohammad, Saif M. and
        Ruder, Sebastian and others",
      booktitle = "Proceedings of the 12th Joint Conference on Lexical and Computational Semantics (*SEM 2023)",
      month = jul,
      year = "2023",
      address = "Toronto, Canada",
      publisher = "Association for Computational Linguistics",
      url = "https://aclanthology.org/2023.semeval-1.229",
      pages = "1668--1687"
  }
  ```

### Self-Collected Dataset (YouTube Comments)
- **Collection Method**: Self-collected top-level public comments fetched via the **YouTube Data API v3** (`commentThreads.list`, up to 150 comments per video listed in `data/self_collected/video_ids.txt`) using `src/collect_youtube.py`.
- **Collection Date**: `2026-12-16`
- **Sample Count**: **183 labeled Amharic comments** across **3 videos** (`dating_show`: 111, `food_challenge`: 38, `school_debate`: 34), saved in `data/self_collected/youtube_labeled.csv` and `data/self_collected/self_collected.csv`.
- **Amharic-Only Filters (`src/lang_filter.py`)**: Retains comments with Ethiopic letter ratio `>= 0.70` (over Unicode letters only), Latin letters `<= 10%`, no Tigrinya markers (word-initial `ኣ` or Tigrinya whole-word markers `ዝ`, `እዩ`, `እየ`, `ኢዩ`, `ኮይኑ`, `ምስ`, `ናይ`, `እዮም`, `እንተ`, `ክኸውን`), and `>= 3` words (with optional GlotLID fastText verification via `--langid`).
- **Anonymization (`src/anonymize.py`)**: Author names, channel IDs, comment IDs, and links are never saved. Only `text`, `label`, `source` (`youtube`), `topic`/`video_topic`, and collection `date` (`YYYY-MM-DD`) are retained after redacting phone numbers (`<PHONE>`), emails (`<EMAIL>`), URLs (`<URL>`), and `@handles` (`<USER>`) and removing exact duplicates.
- **Labeling**: Sentiment labels (`positive`, `neutral`, `negative`) were **LLM-assisted and then reviewed by the author**. See [data/self_collected/README.md](data/self_collected/README.md) for schema and annotation guidelines.
- **How to Run the Collector**:
  ```powershell
  $env:YOUTUBE_API_KEY = "YOUR_YOUTUBE_DATA_API_V3_KEY"
  python src/collect_youtube.py
  ```

Pilot survey: an anonymous Google Form (consent required, no personal data) for self-written Amharic opinions collected 7 respondents (all from Addis Ababa, aged 18-24) and 15 usable opinions. Too small and homogeneous for evaluation or a regional bias test, so it was excluded from all results. Raw responses are not published.

## Results

- **AfriSenti Test (`n = 1,999`)**:
  - TF-IDF + Logistic Regression: Macro-F1 `0.4960`, Weighted-F1 `0.5831`, Accuracy `0.5373` (`results/tfidf_metrics.json`)
  - Fine-tuned Afro-XLMR BERT: Macro-F1 `0.5995`, Weighted-F1 `0.7067`, Accuracy `0.6723` (`results/bert_metrics.json`)
- **Self-Collected YouTube Comments (`n = 183`)**:
  - TF-IDF + Logistic Regression: Macro-F1 `0.4113`, Weighted-F1 `0.4968`, Accuracy `0.4699` (`results/youtube_metrics.json`)
  - Fine-tuned Afro-XLMR BERT: Macro-F1 `0.4647`, Weighted-F1 `0.5751`, Accuracy `0.5792` (`results/youtube_metrics.json`)

## Ethical Audit

- **Bias & Subgroup Audit**: `results/audit_bias_v2.json` — counterfactual template tests (`SYNTHETIC TEMPLATES`), political vs. non-political AfriSenti test subgroups with 1,000-resample paired bootstrap 95% CIs, and train-to-test label shift analysis.
- **Privacy Audit**: `results/audit_privacy_v2.json` — PII scan (`phone`, `email`, `url`, `@handle` split into `@user` vs. other handles) and redacted context examples for Latin names and Amharic honorifics.
- **Entity-Masking Mitigation (`<ENTITY>`)**: `results/mitigation_v2.json` — reduces political term spread (`max - min P(negative)`) from `0.0678` (TF-IDF) / `0.0710` (BERT) to `0.0000` while maintaining test Macro-F1 (`0.4960 -> 0.5087` TF-IDF; `0.5995 -> 0.6024` BERT).
