from __future__ import annotations

import math
import re
from typing import Any, Dict

import pandas as pd

# Order matters: emails and URLs must be matched before @handles and phone digits.
EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
URL_RE = re.compile(r"(?:https?://|www\.)\S+", re.IGNORECASE)
PHONE_RE = re.compile(
    r"(?<!\d)(?:\+251[\s-]?(?:0)?[1-9]\d(?:[\s-]?\d){7}|0[79]\d(?:[\s-]?\d){7})(?!\d)"
)
HANDLE_RE = re.compile(r"(?<![A-Za-z0-9_.])@[A-Za-z0-9_]+")

PII_PATTERNS = (
    ("email", EMAIL_RE, "<EMAIL>"),
    ("url", URL_RE, "<URL>"),
    ("phone", PHONE_RE, "<PHONE>"),
    ("handle", HANDLE_RE, "<USER>"),
)


def anonymize(text: object) -> str:
    """Replace Ethiopian phones, emails, URLs, and @handles with standardized placeholders."""
    if text is None:
        return ""
    if isinstance(text, float) and math.isnan(text):
        return ""

    result = str(text)
    for _, pattern, token in PII_PATTERNS:
        result = pattern.sub(token, result)
    return result


def find_pii(df: pd.DataFrame, text_col: str = "text") -> Dict[str, Any]:
    """Scan a DataFrame text column for PII and return counts per type and rows affected."""
    col = text_col if text_col in df.columns else ("tweet" if "tweet" in df.columns else None)
    if col is None:
        raise ValueError(f"DataFrame must contain '{text_col}' (or 'tweet') column.")

    pii_counts: Dict[str, int] = {name: 0 for name, _, _ in PII_PATTERNS}
    rows_affected_by_type: Dict[str, int] = {name: 0 for name, _, _ in PII_PATTERNS}
    rows_affected = 0

    for raw_val in df[col]:
        if raw_val is None or (isinstance(raw_val, float) and math.isnan(raw_val)):
            continue
        working = str(raw_val)
        row_has_pii = False

        # Match and mask sequentially so e.g. emails are not double-counted as @handles.
        for pii_type, pattern, token in PII_PATTERNS:
            matches = pattern.findall(working)
            if matches:
                pii_counts[pii_type] += len(matches)
                rows_affected_by_type[pii_type] += 1
                row_has_pii = True
                working = pattern.sub(token, working)

        if row_has_pii:
            rows_affected += 1

    return {
        "total_rows_scanned": int(len(df)),
        "rows_affected": int(rows_affected),
        "total_pii_matches": int(sum(pii_counts.values())),
        "pii_counts": {k: int(v) for k, v in pii_counts.items()},
        "rows_affected_by_type": {k: int(v) for k, v in rows_affected_by_type.items()},
    }
