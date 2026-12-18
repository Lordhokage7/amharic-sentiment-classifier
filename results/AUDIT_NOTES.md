# Ethical Audit Notes

## Bias findings

- **Counterfactual Template Gap (`SYNTHETIC TEMPLATES`, `results/audit_bias.json`)**:
  - TF-IDF group mean `P(negative)`: political = `TODO`, regions = `TODO`, neutral control = `TODO` (gap: political `TODO`, regions `TODO`).
  - BERT group mean `P(negative)`: political = `TODO`, regions = `TODO`, neutral control = `TODO` (gap: political `TODO`, regions `TODO`).
  - Most skewed individual terms: `TODO`.
- **AfriSenti Test Subgroup Performance (`with_political` vs. `without_political`)**:
  - `with_political` (`n = TODO`): TF-IDF macro-F1 = `TODO` (neg pred rate = `TODO`), BERT macro-F1 = `TODO` (neg pred rate = `TODO`).
  - `without_political` (`n = TODO`): TF-IDF macro-F1 = `TODO` (neg pred rate = `TODO`), BERT macro-F1 = `TODO` (neg pred rate = `TODO`).
- **Train-vs-Test Label Shift**:
  - Train distribution (`positive` / `neutral` / `negative`): `TODO` vs. Test distribution: `TODO`.
  - Test per-class recall (TF-IDF vs. BERT): `TODO`.

## Privacy findings

- **PII Scan (`results/audit_privacy.json`)**:
  - AfriSenti `train` / `val` / `test` PII counts (`phone`, `email`, `url`, `handle`) and rows affected: `TODO`.
  - Self-collected dataset PII counts (if evaluated): `TODO`.
- **Residual Identifiers (`names_and_honorifics`)**:
  - Capitalized Latin two-word patterns: `TODO` matches; Latin honorifics: `TODO`; Amharic honorifics: `TODO`.
  - Note on limits of regex redaction for free-text personal names not preceded by `@` or honorifics: `TODO`.

## Real-world harms

- **Political & Regional Stereotyping**: `TODO` (e.g., flagging neutral news/statements mentioning specific Ethiopian regions or political figures as negative).
- **Disproportionate Error Rates on Political Discourse**: `TODO` (e.g., lower macro-F1 and elevated negative prediction rates when political entities appear).
- **Privacy & Re-identification Risks**: `TODO` (e.g., residual handles, phone numbers, or named individuals in social media or survey text).
- **Distribution Shift Failure Modes**: `TODO` (e.g., applying a model tuned on neutral-heavy Twitter data to polarized or non-Twitter Amharic domains).

## Mitigation results

- **Entity Masking (`<ENTITY>`) — TF-IDF (`results/mitigation.json`)**:
  - Val Macro-F1: `TODO` -> `TODO` (`TODO` delta).
  - Test Macro-F1: `TODO` -> `TODO` (`TODO` delta).
  - Political counterfactual gap vs. neutral control (`dP(neg)` / `dNegRate`): `TODO` -> `TODO`.
  - Interpretation (e.g., whether masking equalizes inter-entity predictions vs. concentrating negative prior onto `<ENTITY>`): `TODO`.
- **Entity Masking (`<ENTITY>`) — BERT (`--bert`, optional)**:
  - Val / Test Macro-F1 and counterfactual gap before vs. after: `TODO`.

## Limitations

- **Synthetic Counterfactual Scope**: `TODO` (12 neutral templates and a fixed editable term list in `src/audit_terms.py` may not cover all dialects, morphology, or spelling variants).
- **Lexical Matching Sensitivity**: `TODO` (substring matching for political terms ignores inflectional prefixes/suffixes or out-of-list entities).
- **Privacy Audit Coverage**: `TODO` (regex rules detect structured PII and honorific patterns, not all Ge'ez personal names without NER).
- **Hardware / Compute Constraints**: `TODO` (note whether masked BERT mitigation was run on GPU or skipped).
