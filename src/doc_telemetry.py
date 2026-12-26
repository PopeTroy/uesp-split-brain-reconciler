import re
from typing import Any, Dict, Tuple

_WORD_RE = re.compile(r"[A-Za-z']+")
_SUSPICIOUS_TOKEN_RE = re.compile(r"\b(?:teh|recieve|seperate|occured|definately|untill|alot|adn|wiht)\b", re.I)
_DOUBLE_SPACE_RE = re.compile(r"[ \t]{2,}")
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")


def extract_document_metrics(doc: Dict[str, Any]) -> Tuple[Dict[str, Any], Dict[str, float]]:
    text = str(doc.get("extracted_text") or doc.get("raw_text") or "").strip()
    status = str(doc.get("_status") or "")
    error = str(doc.get("_error") or "")

    page_errors = 1.0 if (status in {"pdf_parse_error", "awaiting_nvidia_api_key"} or error) else 0.0
    if "%PDF-" in text or "endobj" in text:
        page_errors += 1.0

    replacement_chars = text.count("\ufffd")
    words = _WORD_RE.findall(text)
    word_count = max(1, len(words))

    spelling_hits = len(_SUSPICIOUS_TOKEN_RE.findall(text))
    casing_glitches = sum(
        1 for w in words if len(w) > 3 and not w.isupper() and any(c.isupper() for c in w[1:])
    )
    spacing_glitches = len(_DOUBLE_SPACE_RE.findall(text))

    # Lightweight grammar heuristic: very long run-on segments without punctuation
    sentences = [s for s in _SENTENCE_SPLIT_RE.split(text) if s.strip()]
    long_runs = sum(1 for s in sentences if len(s.split()) > 45) if sentences else (1 if word_count > 45 else 0)

    grammar_score = min(1.0, (grammar_hits := (spacing_glitches + long_runs)) / 10.0)
    spelling_score = min(1.0, (spelling_hits + casing_glitches) / max(5.0, word_count * 0.05))
    page_error_score = min(1.0, page_errors + (0.1 * replacement_chars))

    metrics = {
        "doc_word_count": float(len(words)),
        "doc_page_errors": round(page_error_score, 6),
        "doc_grammar_issues": round(grammar_score, 6),
        "doc_spelling_issues": round(spelling_score, 6),
        "doc_encoding_artifacts": float(replacement_chars),
    }

    content_fields: Dict[str, Any] = {}
    if text and not text.startswith("%PDF-"):
        content_fields["extracted_text"] = text
    content_fields.update(metrics)
    return content_fields, metrics
