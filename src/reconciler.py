import hashlib
import json
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from src.rates import RateMetrics, Snapshot, compute_rates
from src.ugpe_ldow import UGPEResult, evaluate_ugpe_ldow

DEFAULT_CONFIG_PATH = Path(__file__).resolve().parent.parent / "config" / "balanced_demo.json"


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


def _numeric_vector(state: Dict[str, Any], keys: List[str]) -> List[float]:
    vec: List[float] = []
    for k in keys:
        v = state.get(k, 0.0)
        if isinstance(v, (int, float)) and not isinstance(v, bool):
            vec.append(float(v))
        else:
            vec.append(float(sum(ord(ch) for ch in str(v)) % 100) / 100.0)
    return vec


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

    keys_a = set(node_a.keys())
    keys_b = set(node_b.keys())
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

    total = len(all_keys)
    overlap_ratio = 1.0 if total == 0 else len(keys_a & keys_b) / total
    base_delta = 0.0 if total == 0 else abs(overlap_ratio - (matching_count / total))

    state_vec = _numeric_vector(node_a, all_keys)
    target_vec = _numeric_vector(reconciled, all_keys)

    ugpe = evaluate_ugpe_ldow(
        overlap_ratio=overlap_ratio,
        base_delta=base_delta,
        state_vec=state_vec,
        target_vec=target_vec,
        telemetry=tel,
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


if __name__ == "__main__":
    sample_a = {"region": "za-gauteng", "version": 1.2, "max_nodes": 10, "legacy_flag": 1}
    sample_b = {"region": "za-gauteng", "version": 1.3, "max_nodes": 12, "new_mode": 1}

    report = reconcile_states(sample_a, sample_b, strategy="prefer_b", session_id="UESP_DEMO_1054")
    print(json.dumps(asdict(report), indent=2))
