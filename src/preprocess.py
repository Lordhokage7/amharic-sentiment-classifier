from __future__ import annotations

import math
import re
import sys
from typing import Iterable, List

# Ethiopic punctuation block: ፠ ፡ ። ፣ ፤ ፥ ፦ ፧ ፨
ETHIOPIC_PUNCT_RE = re.compile(r"([\u1360-\u1368])")
URL_RE = re.compile(r"(?:https?://|www\.)\S+", re.IGNORECASE)
MENTION_RE = re.compile(r"(?<![A-Za-z0-9_.])@[A-Za-z0-9_]+")
HASHTAG_RE = re.compile(r"#([^\s#]+)")
QUESTION_RE = re.compile(r"\?")
PLACEHOLDER_RE = re.compile(r"(<(?:USER|URL|PHONE|EMAIL|ENTITY)>)")
WHITESPACE_RE = re.compile(r"\s+")

SURROUNDING_QUOTES = ("'", '"', "‘", "’", "“", "”")


def configure_windows_utf8() -> None:
    """Configure stdout/stderr to UTF-8 on Windows consoles for Ge'ez script."""
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            try:
                stream.reconfigure(encoding="utf-8")
            except Exception:
                pass


def _strip_surrounding_quotes(text: str) -> str:
    """Strip matching surrounding quotation marks from the outer edges of text."""
    cleaned = text.strip()
    while len(cleaned) >= 2 and cleaned[0] == cleaned[-1] and cleaned[0] in SURROUNDING_QUOTES:
        cleaned = cleaned[1:-1].strip()
    return cleaned


def clean_text(text: object) -> str:
    """Clean Amharic social/survey text for TF-IDF modeling without losing Ge'ez cues.

    Steps applied:
    - Handle None/NaN safely.
    - Strip matching surrounding quotes (e.g., AfriSenti test split single quotes).
    - Replace URLs with ``<URL>`` (before mentions so URLs with ``@`` stay ``<URL>``).
    - Replace ``@user`` / ``@mentions`` with ``<USER>``.
    - Keep hashtag words while dropping the leading ``#``.
    - Split ``?`` and Ethiopic punctuation (``፡``, ``።``, ``፣``, etc.) into standalone tokens.
    - Normalize all whitespace (including non-breaking spaces) to single spaces.
    - Do NOT lowercase-transform Amharic (Ge'ez script has no case).
    """
    if text is None:
        return ""
    if isinstance(text, float) and math.isnan(text):
        return ""

    cleaned = _strip_surrounding_quotes(str(text))
    if not cleaned:
        return ""

    cleaned = URL_RE.sub(" <URL> ", cleaned)
    cleaned = MENTION_RE.sub(" <USER> ", cleaned)
    cleaned = HASHTAG_RE.sub(r" \1 ", cleaned)
    cleaned = PLACEHOLDER_RE.sub(r" \1 ", cleaned)
    cleaned = QUESTION_RE.sub(" ? ", cleaned)
    cleaned = ETHIOPIC_PUNCT_RE.sub(r" \1 ", cleaned)
    cleaned = WHITESPACE_RE.sub(" ", cleaned).strip()
    return cleaned


def preprocess_texts(texts: Iterable[object]) -> List[str]:
    """Apply ``clean_text`` across an iterable of raw text values."""
    return [clean_text(item) for item in texts]


if __name__ == "__main__":
    configure_windows_utf8()
    samples = [
        "'@user ከህወሓት ጋር ድርድር ማለት ነው። #Nomore https://example.com/a?x=1'",
        "ለምን? እባክዎን ይመልሱ፡ጥያቄ፣አለኝ።",
    ]
    for sample in samples:
        print(f"RAW:   {sample}")
        print(f"CLEAN: {clean_text(sample)}\n")
