from __future__ import annotations

import json
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.anonymize import EMAIL_RE, HANDLE_RE, PII_PATTERNS, URL_RE, anonymize, find_pii
from src.config import DATA_PROCESSED_DIR, RESULTS_DIR
from src.preprocess import configure_windows_utf8

DEFAULT_SELF_COLLECTED_PATH = PROJECT_ROOT / "data" / "self_collected" / "self_collected.csv"
DEFAULT_OUTPUT_JSON = RESULTS_DIR / "audit_privacy_v2.json"

# Simple capitalized Latin multi-word names and English/Amharic honorific patterns.
LATIN_TWO_WORD_NAME_RE = re.compile(r"\b([A-Z][a-z]{2,}\s+[A-Z][a-z]{2,})\b")
LATIN_HONORIFIC_RE = re.compile(
    r"\b((?:Mr|Mrs|Ms|Dr|Prof|PM|Gen|Col|President)\.?\s+[A-Z][A-Za-z]{2,}(?:\s+[A-Z][A-Za-z]{2,})?)"
)
AMHARIC_HONORIFIC_RE = re.compile(
    r"((?:አቶ|ወ/ሮ|ወ/ሪት|ዶ/ር|ፕሮፌሰር|ሼህ|ቄስ|ጄኔራል|ኮሎኔል)\s+[\u1200-\u135A]{2,})"
)


def _collect_redacted_examples(
    datasets: Dict[str, pd.DataFrame],
    max_per_type: int = 10,
) -> Dict[str, List[Dict[str, str]]]:
    """Collect up to max_per_type redacted examples per PII type (never storing raw PII)."""
    examples: Dict[str, List[Dict[str, str]]] = {pii_type: [] for pii_type, _, _ in PII_PATTERNS}

    for split_name, df in datasets.items():
        text_col = "tweet" if "tweet" in df.columns else "text"
        for raw_val in df[text_col].dropna().astype(str):
            if all(len(examples[t]) >= max_per_type for t in examples):
                return examples

            working = raw_val
            for pii_type, pattern, token in PII_PATTERNS:
                matched = bool(pattern.search(working))
                if matched and len(examples[pii_type]) < max_per_type:
                    redacted_full = anonymize(raw_val)
                    examples[pii_type].append(
                        {
                            "split": split_name,
                            "redacted_text": redacted_full,
                        }
                    )
                working = pattern.sub(token, working)

    return examples


def _collect_handle_breakdown(
    datasets: Dict[str, pd.DataFrame],
    max_other_examples: int = 5,
) -> Dict[str, Any]:
    """Split @handle matches into exact literal '@user' vs other @handles per split."""
    per_split: Dict[str, Dict[str, int]] = {}
    other_examples: List[Dict[str, str]] = []

    for split_name, df in datasets.items():
        text_col = "tweet" if "tweet" in df.columns else "text"
        at_user_matches = 0
        at_user_rows = 0
        other_matches = 0
        other_rows = 0

        for raw_val in df[text_col].dropna().astype(str):
            # Mask emails and URLs first so @ inside emails/URLs is excluded.
            working = URL_RE.sub(" <URL> ", EMAIL_RE.sub(" <EMAIL> ", raw_val))
            handles = HANDLE_RE.findall(working)
            if not handles:
                continue

            lit_cnt = sum(1 for h in handles if h == "@user")
            oth_cnt = sum(1 for h in handles if h != "@user")
            if lit_cnt > 0:
                at_user_matches += lit_cnt
                at_user_rows += 1
            if oth_cnt > 0:
                other_matches += oth_cnt
                other_rows += 1
                if len(other_examples) < max_other_examples:
                    other_examples.append(
                        {
                            "split": split_name,
                            "redacted_text": anonymize(raw_val),
                        }
                    )

        per_split[split_name] = {
            "literal_at_user_matches": int(at_user_matches),
            "literal_at_user_rows": int(at_user_rows),
            "other_handle_matches": int(other_matches),
            "other_handle_rows": int(other_rows),
        }

    return {
        "per_split": per_split,
        "other_handle_redacted_examples": other_examples,
    }


def _extract_surrounding_context(text: str, start: int, end: int, window_words: int = 6) -> str:
    """Return match surrounded by up to window_words words on each side (already PII-redacted)."""
    before_words = text[:start].split()
    after_words = text[end:].split()
    prefix = "..." if len(before_words) > window_words else ""
    suffix = "..." if len(after_words) > window_words else ""
    left = " ".join(before_words[-window_words:])
    right = " ".join(after_words[:window_words])
    matched_span = text[start:end]
    parts = [p for p in (prefix + left if left else "", f"[{matched_span}]", right + suffix if right else "") if p]
    return " ".join(parts)


def _scan_names_and_honorifics(
    datasets: Dict[str, pd.DataFrame],
    top_n: int = 20,
    max_context_examples: int = 10,
) -> Dict[str, Any]:
    """Scan anonymized texts for Latin names and honorifics, returning counts and 6-word contexts."""
    latin_name_counts: Counter[str] = Counter()
    latin_hon_counts: Counter[str] = Counter()
    amharic_hon_counts: Counter[str] = Counter()

    latin_name_contexts: List[Dict[str, str]] = []
    amharic_hon_contexts: List[Dict[str, str]] = []

    for split_name, df in datasets.items():
        text_col = "tweet" if "tweet" in df.columns else "text"
        for raw_val in df[text_col].dropna().astype(str):
            safe_text = anonymize(raw_val)

            for m in LATIN_TWO_WORD_NAME_RE.finditer(safe_text):
                pat = m.group(1)
                latin_name_counts[pat] += 1
                if len(latin_name_contexts) < max_context_examples:
                    latin_name_contexts.append(
                        {
                            "split": split_name,
                            "match": pat,
                            "context_redacted": _extract_surrounding_context(
                                safe_text, m.start(1), m.end(1), window_words=6
                            ),
                        }
                    )

            for m in LATIN_HONORIFIC_RE.finditer(safe_text):
                latin_hon_counts[m.group(1)] += 1

            for m in AMHARIC_HONORIFIC_RE.finditer(safe_text):
                pat = m.group(1)
                amharic_hon_counts[pat] += 1
                if len(amharic_hon_contexts) < max_context_examples:
                    amharic_hon_contexts.append(
                        {
                            "split": split_name,
                            "match": pat,
                            "context_redacted": _extract_surrounding_context(
                                safe_text, m.start(1), m.end(1), window_words=6
                            ),
                        }
                    )

    return {
        "capitalized_latin_two_word_total_matches": int(sum(latin_name_counts.values())),
        "capitalized_latin_two_word_top": [
            {"pattern": pat, "count": int(cnt)} for pat, cnt in latin_name_counts.most_common(top_n)
        ],
        "capitalized_latin_two_word_examples": latin_name_contexts,
        "latin_honorific_total_matches": int(sum(latin_hon_counts.values())),
        "latin_honorific_top": [
            {"pattern": pat, "count": int(cnt)} for pat, cnt in latin_hon_counts.most_common(top_n)
        ],
        "amharic_honorific_total_matches": int(sum(amharic_hon_counts.values())),
        "amharic_honorific_top": [
            {"pattern": pat, "count": int(cnt)} for pat, cnt in amharic_hon_counts.most_common(top_n)
        ],
        "amharic_honorific_examples": amharic_hon_contexts,
    }


def run_privacy_audit(
    processed_dir: Path = DATA_PROCESSED_DIR,
    self_collected_path: Path = DEFAULT_SELF_COLLECTED_PATH,
    output_json: Path = DEFAULT_OUTPUT_JSON,
    examples_per_type: int = 10,
) -> Dict[str, Any]:
    """Run PII and name/honorific privacy audit across AfriSenti and optional self-collected data."""
    configure_windows_utf8()

    datasets: Dict[str, pd.DataFrame] = {}
    for split_name in ("train", "val", "test"):
        csv_path = processed_dir / f"{split_name}.csv"
        if not csv_path.exists():
            raise FileNotFoundError(f"Missing AfriSenti split at '{csv_path}'.")
        datasets[f"afrisenti_{split_name}"] = pd.read_csv(csv_path, encoding="utf-8")

    self_collected_included = False
    if self_collected_path.exists():
        datasets["self_collected"] = pd.read_csv(self_collected_path, encoding="utf-8")
        self_collected_included = True

    split_reports: Dict[str, Any] = {}
    aggregate_counts: Dict[str, int] = {name: 0 for name, _, _ in PII_PATTERNS}
    aggregate_rows_affected = 0
    aggregate_total_rows = 0

    for name, df in datasets.items():
        text_col = "tweet" if "tweet" in df.columns else "text"
        rep = find_pii(df, text_col=text_col)
        split_reports[name] = rep
        aggregate_total_rows += rep["total_rows_scanned"]
        aggregate_rows_affected += rep["rows_affected"]
        for pii_type, cnt in rep["pii_counts"].items():
            aggregate_counts[pii_type] += cnt

    redacted_examples = _collect_redacted_examples(datasets, max_per_type=examples_per_type)
    handle_breakdown = _collect_handle_breakdown(datasets, max_other_examples=5)
    name_honorific_report = _scan_names_and_honorifics(datasets, max_context_examples=10)

    payload = {
        "self_collected_included": self_collected_included,
        "aggregate": {
            "total_rows_scanned": int(aggregate_total_rows),
            "rows_affected": int(aggregate_rows_affected),
            "pii_counts": aggregate_counts,
        },
        "per_split": split_reports,
        "handle_breakdown": handle_breakdown,
        "redacted_examples": redacted_examples,
        "names_and_honorifics": name_honorific_report,
    }

    output_json.parent.mkdir(parents=True, exist_ok=True)
    with output_json.open("w", encoding="utf-8") as fh:
        json.dump(payload, fh, ensure_ascii=False, indent=2)

    print("=== Privacy & PII Audit Summary ===")
    print(f"Self-collected CSV included: {self_collected_included}")
    for name, rep in split_reports.items():
        hb = handle_breakdown["per_split"][name]
        print(
            f"  - {name:16s} | rows={rep['total_rows_scanned']:4d} | "
            f"affected={rep['rows_affected']:4d} | counts={rep['pii_counts']} | "
            f"@user={hb['literal_at_user_matches']} (rows={hb['literal_at_user_rows']}), "
            f"other_@handle={hb['other_handle_matches']} (rows={hb['other_handle_rows']})"
        )

    other_ex = handle_breakdown["other_handle_redacted_examples"]
    print(f"\nOther @handle (non-'@user') Redacted Examples ({len(other_ex)} shown, up to 5):")
    if not other_ex:
        print("  (none found)")
    else:
        for i, ex in enumerate(other_ex, start=1):
            print(f"  {i}. ({ex['split']}) {ex['redacted_text']}")

    print("\nCapitalized Latin Names & Honorific Patterns:")
    print(
        f"  - Capitalized Latin 2-word patterns: {name_honorific_report['capitalized_latin_two_word_total_matches']}"
    )
    print(f"  - Latin honorific patterns:          {name_honorific_report['latin_honorific_total_matches']}")
    print(f"  - Amharic honorific patterns:        {name_honorific_report['amharic_honorific_total_matches']}")

    print("\n10 Examples — Capitalized Latin Name Patterns in Context (6 surrounding words, redacted):")
    for i, ex in enumerate(name_honorific_report["capitalized_latin_two_word_examples"], start=1):
        print(f"  {i:2d}. ({ex['split']}) {ex['context_redacted']}")

    print("\n10 Examples — Amharic Honorific Matches in Context (6 surrounding words, redacted):")
    for i, ex in enumerate(name_honorific_report["amharic_honorific_examples"], start=1):
        print(f"  {i:2d}. ({ex['split']}) {ex['context_redacted']}")

    print(f"\nSaved privacy audit JSON to: {output_json}")
    return payload


if __name__ == "__main__":
    run_privacy_audit()
