from __future__ import annotations

import sys
import unittest
from pathlib import Path
from unittest.mock import patch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src import lang_filter
from src.lang_filter import TIGRINYA_WHOLE_WORDS, is_amharic


class TestLangFilter(unittest.TestCase):
    """Unit tests for Amharic language and script filtering."""

    def test_valid_amharic_passes(self) -> None:
        text = "ይህ የቴሌቪዥን ፕሮግራም በጣም ጥሩ እና አስተማሪ ነው።"
        passed, reason = is_amharic(text)
        self.assertTrue(passed)
        self.assertEqual(reason, "ok")

    def test_amharic_with_emoji_digits_and_punctuation_passes(self) -> None:
        text = "በ2019 ዓ.ም ፕሮግራሙ በጣም ምርጥ ነበር!! ❤️👏🔥"
        passed, reason = is_amharic(text)
        self.assertTrue(passed)
        self.assertEqual(reason, "ok")

    def test_tigrinya_start_letter_rejected(self) -> None:
        text = "እዚ መደብ ብጣዕሚ ጽቡቕ ኣሎ ነይሩ"
        passed, reason = is_amharic(text)
        self.assertFalse(passed)
        self.assertEqual(reason, "tigrinya_marker")

    def test_tigrinya_whole_words_rejected(self) -> None:
        for marker in TIGRINYA_WHOLE_WORDS:
            text = f"እዚ ሓሳብ {marker} ብጣዕሚ ጽቡቕ።"
            passed, reason = is_amharic(text)
            self.assertFalse(passed, msg=f"Expected rejection for Tigrinya word '{marker}'")
            self.assertEqual(reason, "tigrinya_marker")

    def test_latin_script_rejected(self) -> None:
        passed, reason = is_amharic("This Ethiopian talk show episode is really great!")
        self.assertFalse(passed)
        self.assertEqual(reason, "low_ethiopic_ratio")

    def test_mixed_over_10_percent_latin_rejected(self) -> None:
        # 12 Ethiopic letters + 3 Latin letters ("bro") -> 3/15 = 20% Latin (> 10%)
        text = "በጣም ጥሩ ስራ ነው bro"
        passed, reason = is_amharic(text)
        self.assertFalse(passed)
        self.assertEqual(reason, "too_much_latin")

    def test_emoji_only_and_empty_rejected(self) -> None:
        for sample in ("😂😂❤️🔥", "123456 !!!", "", "   ", None):
            passed, reason = is_amharic(sample)
            self.assertFalse(passed)
            self.assertEqual(reason, "no_letters")

    def test_too_few_words_rejected(self) -> None:
        passed, reason = is_amharic("በጣም ጥሩ")
        self.assertFalse(passed)
        self.assertEqual(reason, "too_few_words")

    def test_langid_fallback_when_unavailable(self) -> None:
        text = "ይህ የቴሌቪዥን ፕሮግራም በጣም ጥሩ እና አስተማሪ ነው።"
        with patch.object(lang_filter, "_get_glotlid_model", return_value=None):
            passed, reason = is_amharic(text, use_langid=True)
        self.assertTrue(passed)
        self.assertEqual(reason, "ok")


if __name__ == "__main__":
    unittest.main(verbosity=2)
