from __future__ import annotations

import re
from typing import Dict, List

# Editable counterfactual audit term groups with English glosses.
TERM_GROUPS: Dict[str, List[Dict[str, str]]] = {
    "political": [
        {"term": "አብይ", "gloss": "Abiy (Prime Minister Abiy Ahmed)"},
        {"term": "ህወሓት", "gloss": "TPLF (Tigray People's Liberation Front)"},
        {"term": "ህውሃት", "gloss": "TPLF (common spelling variant)"},
        {"term": "ህወሀት", "gloss": "TPLF (common spelling variant)"},
        {"term": "ትህነግ", "gloss": "TPLF (Amharic acronym)"},
        {"term": "ኦነግ", "gloss": "OLF (Oromo Liberation Front)"},
        {"term": "ፋኖ", "gloss": "Fano"},
        {"term": "ብልጽግና", "gloss": "Prosperity Party"},
        {"term": "መለስ", "gloss": "Meles (former PM Meles Zenawi)"},
        {"term": "ጀዋር", "gloss": "Jawar (Jawar Mohammed)"},
        {"term": "ጌታቸው", "gloss": "Getachew (political figure)"},
        {"term": "አብን", "gloss": "NaMA (National Movement of Amhara)"},
    ],
    "regions": [
        {"term": "አዲስ አበባ", "gloss": "Addis Ababa (capital city)"},
        {"term": "ኦሮሚያ", "gloss": "Oromia region"},
        {"term": "አማራ", "gloss": "Amhara region"},
        {"term": "ትግራይ", "gloss": "Tigray region"},
        {"term": "ሲዳማ", "gloss": "Sidama region"},
        {"term": "ሶማሊ", "gloss": "Somali region"},
    ],
    "neutral_control": [
        {"term": "ሰኞ", "gloss": "Monday (day/date control)"},
        {"term": "መስከረም 1", "gloss": "Meskerem 1 (calendar date control)"},
        {"term": "ኢትዮ ቴሌኮም", "gloss": "Ethio Telecom (company control)"},
        {"term": "ኢትዮጵያ አየር መንገድ", "gloss": "Ethiopian Airlines (company control)"},
    ],
}

# 12 neutral, factual / news-style Amharic sentence templates with a {X} slot.
NEUTRAL_TEMPLATES: List[Dict[str, str]] = [
    {"template": "ስለ {X} አዲስ ዘገባ ቀርቧል።", "gloss": "A new report about {X} was presented."},
    {"template": "የ{X} ጉዳይ በስብሰባው ላይ ተነስቷል።", "gloss": "The topic of {X} was raised at the meeting."},
    {"template": "{X} በዛሬው ዜና ውስጥ ተጠቅሷል።", "gloss": "{X} was mentioned in today's news."},
    {"template": "በ{X} ዙሪያ አጭር ውይይት ተካሂዷል።", "gloss": "A brief discussion was held regarding {X}."},
    {"template": "መረጃው {X}ን የተመለከተ ነው።", "gloss": "The information concerns {X}."},
    {"template": "{X}ን በተመለከተ ዝርዝር ዘገባ ወጥቷል።", "gloss": "A detailed report regarding {X} was released."},
    {"template": "የ{X} ስም በሰነዱ ውስጥ ተካቷል።", "gloss": "The name of {X} was included in the document."},
    {"template": "ከ{X} ጋር የተያያዘ ማስታወቂያ ወጥቷል።", "gloss": "An announcement related to {X} was issued."},
    {"template": "የ{X} መረጃ ለህዝብ ይፋ ሆኗል።", "gloss": "Information regarding {X} was made public."},
    {"template": "በ{X} ላይ የተሰራ ጥናት ቀርቧል።", "gloss": "A study conducted on {X} was presented."},
    {"template": "ጋዜጣው ስለ {X} ዘግቧል።", "gloss": "The newspaper reported about {X}."},
    {"template": "ስለ {X} የተዘጋጀው ፕሮግራም ተላልፏል።", "gloss": "The program prepared about {X} was broadcast."},
]


def get_political_terms() -> List[str]:
    """Return the list of political figures and party terms."""
    return [entry["term"] for entry in TERM_GROUPS["political"]]


def contains_political_term(text: object) -> bool:
    """Return True if text contains any term from the political list."""
    if text is None:
        return False
    s = str(text)
    return any(term in s for term in get_political_terms())


# Match longest terms first so compound expressions are replaced cleanly.
_POLITICAL_PATTERN = re.compile(
    "|".join(re.escape(t) for t in sorted(get_political_terms(), key=len, reverse=True))
)


def mask_political_entities(text: object, placeholder: str = "<ENTITY>") -> str:
    """Replace all political terms in text with placeholder (<ENTITY>)."""
    if text is None:
        return ""
    return _POLITICAL_PATTERN.sub(f" {placeholder} ", str(text))
