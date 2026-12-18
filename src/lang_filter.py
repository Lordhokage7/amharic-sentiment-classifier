from __future__ import annotations

import math
import re
import unicodedata
from typing import Any, Optional, Tuple

# Editable Tigrinya rejection markers
TIGRINYA_WORD_PREFIXES: Tuple[str, ...] = ("ኣ",)
TIGRINYA_WHOLE_WORDS: Tuple[str, ...] = (
    "ዝ",
    "እዩ",
    "እየ",
    "ኢዩ",
    "ኮይኑ",
    "ምስ",
    "ናይ",
    "እዮም",
    "እንተ",
    "ክኸውን",
)

MIN_ETHIOPIC_RATIO = 0.70
MAX_LATIN_RATIO = 0.10
MIN_WORD_COUNT = 3

GLOTLID_REPO_ID = "cis-lmu/glotlid"
GLOTLID_FILENAME = "model.bin"
GLOTLID_AMHARIC_LABEL = "__label__amh_Ethi"
GLOTLID_MIN_PROB = 0.80

# Extract word tokens across Ethiopic letters and alphanumeric Latin words,
# splitting off Ethiopic punctuation (፡ ። ፣ ፤ ፥ ፦ ፧ ፨) and ASCII punctuation.
_WORD_RE = re.compile(r"[\u1200-\u135A\u1380-\u139F\u2D80-\u2DDF\uAB00-\uAB2FA-Za-z0-9_]+")

_GLOTLID_MODEL: Optional[Any] = None
_GLOTLID_LOAD_FAILED: bool = False


def _is_ethiopic_letter(ch: str) -> bool:
    """Return True if ch is a letter in an Ethiopic Unicode block."""
    code = ord(ch)
    return (
        (0x1200 <= code <= 0x135A)
        or (0x1380 <= code <= 0x139F)
        or (0x2D80 <= code <= 0x2DDF)
        or (0xAB00 <= code <= 0xAB2F)
    )


def _is_latin_letter(ch: str) -> bool:
    """Return True if ch is a Latin-script letter."""
    code = ord(ch)
    if (0x0041 <= code <= 0x005A) or (0x0061 <= code <= 0x007A) or (0x00C0 <= code <= 0x024F):
        return True
    return "LATIN" in unicodedata.name(ch, "")


def _extract_letter_words(text: str) -> list[str]:
    """Extract word tokens containing at least one Unicode letter."""
    tokens = _WORD_RE.findall(text)
    return [tok for tok in tokens if any(unicodedata.category(c).startswith("L") for c in tok)]


def _get_glotlid_model() -> Optional[Any]:
    """Lazily download and load GlotLID fastText model; warn once on failure."""
    global _GLOTLID_MODEL, _GLOTLID_LOAD_FAILED
    if _GLOTLID_MODEL is not None:
        return _GLOTLID_MODEL
    if _GLOTLID_LOAD_FAILED:
        return None

    try:
        import fasttext  # type: ignore
        from huggingface_hub import hf_hub_download

        model_path = hf_hub_download(repo_id=GLOTLID_REPO_ID, filename=GLOTLID_FILENAME)
        _GLOTLID_MODEL = fasttext.load_model(model_path)
        return _GLOTLID_MODEL
    except Exception as exc:
        _GLOTLID_LOAD_FAILED = True
        print(
            f"WARNING: Could not load GlotLID model ({GLOTLID_REPO_ID}): {exc}. "
            "Continuing without GlotLID language-ID check."
        )
        return None


def is_amharic(text: object, use_langid: bool = False) -> Tuple[bool, str]:
    """Check whether text is Amharic in Ge'ez script, returning (passed, reason).

    Steps in order:
      a) Ethiopic letter ratio over letters only (ignoring digits, whitespace,
         emoji, punctuation) must be >= 0.70.
      b) Reject if > 10% of letters are Latin.
      c) Reject if any word starts with ኣ or matches TIGRINYA_WHOLE_WORDS.
      d) Require >= 4 words.
      e) Optional GlotLID check (__label__amh_Ethi with prob >= 0.80).
    """
    if text is None or (isinstance(text, float) and math.isnan(text)):
        return False, "no_letters"

    raw = str(text).strip()
    if not raw:
        return False, "no_letters"

    letters = [ch for ch in raw if unicodedata.category(ch).startswith("L")]
    if not letters:
        return False, "no_letters"

    total_letters = len(letters)
    ethiopic_letters = sum(1 for ch in letters if _is_ethiopic_letter(ch))
    if (ethiopic_letters / total_letters) < MIN_ETHIOPIC_RATIO:
        return False, "low_ethiopic_ratio"

    latin_letters = sum(1 for ch in letters if _is_latin_letter(ch))
    if (latin_letters / total_letters) > MAX_LATIN_RATIO:
        return False, "too_much_latin"

    words = _extract_letter_words(raw)
    for word in words:
        if word.startswith(TIGRINYA_WORD_PREFIXES) or word in TIGRINYA_WHOLE_WORDS:
            return False, "tigrinya_marker"

    if len(words) < MIN_WORD_COUNT:
        return False, "too_few_words"

    if use_langid:
        model = _get_glotlid_model()
        if model is not None:
            single_line = " ".join(raw.split())
            labels, probs = model.predict(single_line, k=1)
            top_label = str(labels[0]) if labels else ""
            top_prob = float(probs[0]) if len(probs) > 0 else 0.0
            if top_label != GLOTLID_AMHARIC_LABEL:
                return False, "langid_not_amharic"
            if top_prob < GLOTLID_MIN_PROB:
                return False, "langid_low_confidence"

    return True, "ok"
