import math
import re
from dataclasses import dataclass
from typing import Any, Dict, List, Set, Tuple

_WORD_RE = re.compile(r"[a-z0-9']+")
_NUM_RE = re.compile(r"(?<![A-Za-z0-9_])-?\d+(?:,\d{3})*(?:\.\d+)?%?")
_TYPO_RE = re.compile(
    r"\b(?:teh|recieve|seperate|occured|definately|untill|alot|adn|wiht|wich|goverment)\b",
    re.I,
)
_NEG_WORDS = {"no", "not", "never", "reject", "rejected", "denied", "fail", "failed", "deficit", "loss"}
_POS_WORDS = {"yes", "approved", "pass", "passed", "surplus", "profit", "verified", "compliant"}


@dataclass
class DocumentDiff:
    char_len_a: int
    char_len_b: int
    token_overlap: float
    contextual_mismatch: float
    numeric_delta_sum: float
    numeric_conflict_ratio: float
    polarity_flip_ratio: float
    page_error_rate: float
    grammar_error_rate: float
    spelling_error_rate: float
    encoding_corruption: float
    section_fragmentation: float
    shared_anchors: float
    contradictions: float
    has_content: bool


def _tokenize(text: str) -> List[str]:
    return _WORD_RE.findall(text.lower())


def _extract_numbers(text: str) -> List[float]:
    vals: List[float] = []
    for raw in _NUM_RE.findall(text):
        cleaned = raw.rstrip("%").replace(",", "")
        try:
            v = float(cleaned)
            if math.isfinite(v):
                vals.append(v)
        except ValueError:
            continue
    return vals


def _doc_quality(doc: Dict[str, Any]) -> Tuple[str, float, float, float, float, float]:
    text = str(doc.get("extracted_text") or doc.get("raw_text") or "").strip()
    status = str(doc.get("_status") or "")
    err = str(doc.get("_error") or "")

    page_err = 1.0 if (status in {"pdf_parse_error", "awaiting_nvidia_api_key"} or err) else 0.0
    if "%PDF-" in text or "endobj" in text:
        text = ""
        page_err = 1.0

    enc_corr = min(1.0, text.count("\ufffd") / 20.0)
    tokens = _tokenize(text)
    word_count = max(1, len(tokens))

    typos = len(_TYPO_RE.findall(text))
    casing_glitches = sum(
        1 for w in text.split() if len(w) > 3 and not w.isupper() and any(c.isupper() for c in w[1:])
    )
    spell_rate = min(1.0, (typos + 0.5 * casing_glitches) / max(10.0, word_count * 0.04))

    double_spaces = len(re.findall(r"[ \t]{3,}", text))
    sentences = [s for s in re.split(r"(?<=[.!?])\s+", text) if s.strip()]
    run_ons = sum(1 for s in sentences if len(s.split()) > 45)
    gram_rate = min(1.0, (double_spaces + run_ons) / 8.0)

    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    frag = 0.0 if not lines else min(1.0, sum(1 for ln in lines if len(ln.split()) < 3) / len(lines))
    return text, page_err, spell_rate, gram_rate, enc_corr, frag


def compare_documents(node_a: Dict[str, Any], node_b: Dict[str, Any]) -> DocumentDiff:
    text_a, pe_a, sp_a, gr_a, ec_a, fr_a = _doc_quality(node_a)
    text_b, pe_b, sp_b, gr_b, ec_b, fr_b = _doc_quality(node_b)

    has_content = bool(text_a and text_b)
    tok_a = _tokenize(text_a)
    tok_b = _tokenize(text_b)
    set_a: Set[str] = set(tok_a)
    set_b: Set[str] = set(tok_b)

    union_len = len(set_a | set_b)
    overlap = (len(set_a & set_b) / union_len) if union_len else (1.0 if (pe_a == 0.0 and pe_b == 0.0) else 0.0)
    contextual_mismatch = 1.0 - overlap

    nums_a = _extract_numbers(text_a)
    nums_b = _extract_numbers(text_b)
    pair_count = min(len(nums_a), len(nums_b))
    num_diffs = [abs(nums_a[i] - nums_b[i]) for i in range(pair_count)]
    num_delta_sum = sum(num_diffs)
    num_conflicts = sum(
        1 for i in range(pair_count) if abs(nums_a[i] - nums_b[i]) > 1e-6 * max(1.0, abs(nums_b[i]))
    )
    num_conflict_ratio = (num_conflicts / max(1, max(len(nums_a), len(nums_b)))) if (nums_a or nums_b) else 0.0

    pol_a = (1 if set_a & _POS_WORDS else 0) - (1 if set_a & _NEG_WORDS else 0)
    pol_b = (1 if set_b & _POS_WORDS else 0) - (1 if set_b & _NEG_WORDS else 0)
    polarity_flip = 1.0 if (pol_a * pol_b < 0) else 0.0

    shared_anchors = float(len(set_a & set_b))
    contradictions = float(num_conflicts) + (5.0 * polarity_flip) + (10.0 * max(pe_a, pe_b))

    return DocumentDiff(
        char_len_a=len(text_a),
        char_len_b=len(text_b),
        token_overlap=round(overlap, 6),
        contextual_mismatch=round(contextual_mismatch, 6),
        numeric_delta_sum=round(num_delta_sum, 6),
        numeric_conflict_ratio=round(num_conflict_ratio, 6),
        polarity_flip_ratio=polarity_flip,
        page_error_rate=round(max(pe_a, pe_b), 6),
        grammar_error_rate=round(0.5 * (gr_a + gr_b), 6),
        spelling_error_rate=round(0.5 * (sp_a + sp_b), 6),
        encoding_corruption=round(max(ec_a, ec_b), 6),
        section_fragmentation=round(0.5 * (fr_a + fr_b), 6),
        shared_anchors=shared_anchors,
        contradictions=contradictions,
        has_content=has_content,
    )


def derive_ugpe_from_diff(
    diff: DocumentDiff,
    conflict_ratio: float,
    missing_ratio: float,
    value_drift: float,
) -> Dict[str, float]:
    """Derive every UGPE/LDOW telemetry input strictly from the Doc A vs Doc B comparison."""
    doc_defect_load = min(
        1.0,
        0.35 * diff.page_error_rate
        + 0.25 * diff.grammar_error_rate
        + 0.25 * diff.spelling_error_rate
        + 0.15 * diff.encoding_corruption,
    )
    bottlenecks = min(
        2.0,
        0.35 * diff.contextual_mismatch
        + 0.25 * diff.numeric_conflict_ratio
        + 0.25 * doc_defect_load
        + 0.15 * conflict_ratio,
    )
    corruption = min(
        1.0,
        0.40 * diff.encoding_corruption
        + 0.30 * diff.page_error_rate
        + 0.20 * diff.polarity_flip_ratio
        + 0.10 * missing_ratio,
    )
    size_delta_ratio = abs(diff.char_len_a - diff.char_len_b) / max(1, max(diff.char_len_a, diff.char_len_b))
    diff_energy = min(1.0, 0.5 * value_drift + 0.3 * size_delta_ratio + 0.2 * diff.contextual_mismatch)

    return {
        "nodes": 2.0 if diff.has_content else 1.0,
        "protocols": max(0.05, diff.token_overlap),
        "filters": max(0.05, 1.0 - missing_ratio),
        "efficiency": max(0.05, 1.0 - min(1.0, 0.6 * bottlenecks + 0.4 * value_drift)),
        "bottlenecks": round(bottlenecks, 6),
        "corruption": round(corruption, 6),
        "p_cool": round(100.0 * (1.0 - diff_energy), 6),
        "gamma": round(10.0 * doc_defect_load, 6),
        "c_ctl": round(10.0 * diff.token_overlap, 6),
        "node_angel_sum": round(max(1.0, diff.shared_anchors), 6),
        "demon_sin_sum": round(diff.contradictions, 6),
        "church_factor": round(max(0.1, diff.token_overlap * 10.0), 6),
        "t_decay": round(max(0.1, 1.0 + size_delta_ratio), 6),
        "s_frag": round(max(0.1, 1.0 + diff.section_fragmentation), 6),
        "horizon_tau": round(1.0 + 10.0 * diff_energy, 6),
        "b_d": round(max(0.05, diff.contextual_mismatch + 0.05), 6),
        "delta_s_r": round(max(0.01, diff.numeric_delta_sum + diff_energy), 6),
        "f_net": round(diff.numeric_delta_sum + 10.0 * diff.numeric_conflict_ratio, 6),
        "p_diss": round(25.0 * doc_defect_load + 15.0 * diff.polarity_flip_ratio, 6),
        "r_e": round(10.0 * diff.numeric_conflict_ratio, 6),
        "trace_t": round(10.0 * diff.token_overlap, 6),
        "r_q": round((diff.polarity_flip_ratio - diff.contextual_mismatch) * 5.0, 6),
        "gamma_phase": round(min(1.0, diff.contextual_mismatch + diff.polarity_flip_ratio), 6),
    }
