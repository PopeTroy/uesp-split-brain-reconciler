import hashlib
import json
import math
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from src.rates import RateMetrics, Snapshot, compute_rates
from src.ugpe_ldow import UGPEResult, evaluate_ugpe_ldow

DEFAULT_CONFIG_PATH = Path(__file__).resolve().parent.parent / "config" / "balanced_demo.json"
METADATA_KEYS = {"_sha256", "_source_file", "_source_url", "_format", "_status", "_error"}


def load_config(config_path: Optional[Path] = None) -> Dict[str, Any]:
    path = config_path or DEFAULT_CONFIG_PATH
    with path.open("r", encoding="utf-8") as fh:
        return json.load(fh)


@dataclass
class DivergenceReport:
    session_id: str
    timestamp_utc: str
    overlap_ratio: float
    shi_score: float
    tti_score: float
    delta: float
    band: str
    recommended_action: str
    missing_in_a: List[str]
    missing_in_b: List[str]
    conflicting_keys: Dict[str, Dict[str, Any]]
    reconciled_state: Dict[str, Any]
    ugpe: UGPEResult
    rates: RateMetrics
    audit_hash: str


def _canonical_json(data: Dict[str, Any]) -> str:
    return json.dumps(data, sort_keys=True, separators=(",", ":"))


def _compute_hash(data: Dict[str, Any]) -> str:
    return hashlib.sha256(_canonical_json(data).encode("utf-8")).hexdigest()[:16]


def classify_delta(delta: float) -> Tuple[str, str]:
    if delta < 0.05:
        return "LOW_DRIFT", "COHERENCE_STABILIZATION"
    if delta <= 0.25:
        return "MID_DRIFT", "ENTANGLEMENT_SWAP_MERGE"
    return "HIGH_DRIFT", "DIMENSIONAL_OVERWRITE_REVIEW"


def _is_number(val: Any) -> bool:
    return isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(float(val))


def _numeric_vector(state: Dict[str, Any], keys: List[str]) -> List[float]:
    vec: List[float] = []
    for k in keys:
        v = state.get(k, 0.0)
        if _is_number(v):
            vec.append(float(v))
        else:
            digest = hashlib.sha256(str(v).encode("utf-8")).digest()
            vec.append(float(int.from_bytes(digest[:2], "big")) / 65535.0)
    return vec


def _derive_dataset_telemetry(
    node_a: Dict[str, Any],
    node_b: Dict[str, Any],
    conflicting_keys: Dict[str, Dict[str, Any]],
    missing_in_a: List[str],
    missing_in_b: List[str],
    overlap_ratio: float,
    explicit_telemetry: Dict[str, float],
) -> Tuple[Dict[str, float], float]:
    """Derive dynamic UGPE/LDOW telemetry directly from Node A vs Node B differences."""
    all_keys = sorted(
        (set(node_a.keys()) | set(node_b.keys())) - METADATA_KEYS
    )
    total = max(1, len(all_keys))

    numeric_diffs: List[float] = []
    numeric_magnitudes: List[float] = []
    text_mismatches = 0
    type_mismatches = 0

    for key, pair in conflicting_keys.items():
        a_val = pair.get("node_a")
        b_val = pair.get("node_b")
        if _is_number(a_val) and _is_number(b_val):
            fa, fb = float(a_val), float(b_val)
            denom = max(abs(fa), abs(fb), 1e-6)
            numeric_diffs.append(min(1.0, abs(fa - fb) / denom))
            numeric_magnitudes.append(abs(fa - fb))
        else:
            if type(a_val) is not type(b_val):
                type_mismatches += 1
            text_mismatches += 1

    conflict_ratio = len(conflicting_keys) / total
    missing_ratio = (len(missing_in_a) + len(missing_in_b)) / (2.0 * total)
    mean_num_drift = (sum(numeric_diffs) / len(numeric_diffs)) if numeric_diffs else 0.0
    total_num_magnitude = sum(numeric_magnitudes)

    # Continuous base drift combining schema asymmetry, conflicts, and numeric divergence
    value_drift = min(
        1.0,
        (0.45 * conflict_ratio) + (0.35 * mean_num_drift) + (0.20 * missing_ratio),
    )

    derived: Dict[str, float] = {
        "nodes": float(max(1, len(node_a) and 1) + max(1, len(node_b) and 1)),
        "protocols": max(0.1, overlap_ratio),
        "filters": max(0.1, 1.0 - missing_ratio),
        "efficiency": max(0.05, 1.0 - value_drift),
        "bottlenecks": round(conflict_ratio + (0.5 * missing_ratio), 6),
        "corruption": round(min(1.0, value_drift + (0.15 * type_mismatches)), 6),
        "f_net": round(total_num_magnitude + (10.0 * len(conflicting_keys)), 6),
        "p_diss": round((25.0 * conflict_ratio) + (15.0 * missing_ratio), 6),
        "r_e": round(mean_num_drift * 10.0, 6),
        "trace_t": round(overlap_ratio * 10.0, 6),
        "r_q": round((conflict_ratio - missing_ratio) * 5.0, 6),
        "gamma_phase": round(min(1.0, conflict_ratio + (0.1 * text_mismatches)), 6),
    }

    # Explicit caller telemetry overrides derived values when provided
    derived.update({k: float(v) for k, v in explicit_telemetry.items()})
    return derived, value_drift


def reconcile_states(
    node_a: Dict[str, Any],
    node_b: Dict[str, Any],
    strategy: str = "prefer_b",
    session_id: str = "UESP_LOCAL_001",
    telemetry: Optional[Dict[str, float]] = None,
    config: Optional[Dict[str, Any]] = None,
    previous_snapshot: Optional[Snapshot] = None,
    t_seconds: float = 1.0,
) -> DivergenceReport:
    cfg = config or load_config()
    tel = telemetry or {}

    keys_a = set(node_a.keys()) - METADATA_KEYS
    keys_b = set(node_b.keys()) - METADATA_KEYS
    all_keys = sorted(keys_a | keys_b)

    missing_in_a = sorted(keys_b - keys_a)
    missing_in_b = sorted(keys_a - keys_b)

    conflicting_keys: Dict[str, Dict[str, Any]] = {}
    reconciled: Dict[str, Any] = {}

    matching_count = 0
    for key in all_keys:
        in_a = key in node_a
        in_b = key in node_b
        if in_a and in_b:
            if node_a[key] == node_b[key]:
                reconciled[key] = node_a[key]
                matching_count += 1
            else:
                conflicting_keys[key] = {"node_a": node_a[key], "node_b": node_b[key]}
                reconciled[key] = node_b[key] if strategy == "prefer_b" else node_a[key]
        elif in_a:
            reconciled[key] = node_a[key]
        else:
            reconciled[key] = node_b[key]

    # Preserve provenance metadata in reconciled_state without polluting drift math
    for meta_key in METADATA_KEYS:
        if meta_key in node_b and strategy == "prefer_b":
            reconciled[meta_key] = node_b[meta_key]
        elif meta_key in node_a and strategy != "prefer_b":
            reconciled[meta_key] = node_a[meta_key]
        elif meta_key in node_b:
            reconciled[meta_key] = node_b[meta_key]
        elif meta_key in node_a:
            reconciled[meta_key] = node_a[meta_key]

    total = len(all_keys)
    overlap_ratio = 1.0 if total == 0 else len(keys_a & keys_b) / total

    derived_tel, value_drift = _derive_dataset_telemetry(
        node_a=node_a,
        node_b=node_b,
        conflicting_keys=conflicting_keys,
        missing_in_a=missing_in_a,
        missing_in_b=missing_in_b,
        overlap_ratio=overlap_ratio,
        explicit_telemetry=tel,
    )

    schema_gap = 0.0 if total == 0 else abs(overlap_ratio - (matching_count / total))
    base_delta = min(1.0, 0.5 * schema_gap + 0.5 * value_drift)

    state_vec = _numeric_vector(node_a, all_keys)
    target_vec = _numeric_vector(reconciled, all_keys)

    ugpe = evaluate_ugpe_ldow(
        overlap_ratio=overlap_ratio,
        base_delta=base_delta,
        state_vec=state_vec,
        target_vec=target_vec,
        telemetry=derived_tel,
        cfg=cfg,
    )

    current_snapshot = Snapshot(
        t_seconds=t_seconds,
        shi=ugpe.shi_curv,
        tti=ugpe.tti_score,
        delta=ugpe.delta_drift_tot,
        state_vec=target_vec,
    )
    rates = compute_rates(previous_snapshot, current_snapshot)

    band, action = classify_delta(ugpe.delta_drift_tot)

    audit_payload = {
        "session_id": session_id,
        "shi": ugpe.shi_curv,
        "tti": ugpe.tti_score,
        "delta": ugpe.delta_drift_tot,
        "g_ugpe": ugpe.g_ugpe_full,
        "rates": asdict(rates),
        "reconciled": reconciled,
    }

    return DivergenceReport(
        session_id=session_id,
        timestamp_utc=datetime.now(timezone.utc).isoformat(),
        overlap_ratio=round(overlap_ratio, 6),
        shi_score=ugpe.shi_curv,
        tti_score=ugpe.tti_score,
        delta=ugpe.delta_drift_tot,
        band=band,
        recommended_action=action,
        missing_in_a=missing_in_a,
        missing_in_b=missing_in_b,
        conflicting_keys=conflicting_keys,
        reconciled_state=reconciled,
        ugpe=ugpe,
        rates=rates,
        audit_hash=_compute_hash(audit_payload),
    )
