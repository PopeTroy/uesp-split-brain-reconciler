import hashlib
import json
from dataclasses import dataclass, asdict
from datetime import datetime, timezone
from typing import Any, Dict, List, Tuple


@dataclass
class DivergenceReport:
    session_id: str
    timestamp_utc: str
    tti_score: float
    shi_score: float
    delta: float
    band: str
    recommended_action: str
    missing_in_a: List[str]
    missing_in_b: List[str]
    conflicting_keys: Dict[str, Dict[str, Any]]
    reconciled_state: Dict[str, Any]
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


def reconcile_states(
    node_a: Dict[str, Any],
    node_b: Dict[str, Any],
    strategy: str = "prefer_b",
    session_id: str = "UESP_LOCAL_001",
) -> DivergenceReport:
    """
    Reconcile two diverging state dictionaries and compute PRCE telemetry.

    strategy:
      - 'prefer_a': keep node_a values on conflict
      - 'prefer_b': keep node_b values on conflict
      - 'manual': flag conflicts without auto-overwriting (keeps node_a as placeholder)
    """
    keys_a = set(node_a.keys())
    keys_b = set(node_b.keys())
    all_keys = keys_a | keys_b

    missing_in_a = sorted(keys_b - keys_a)
    missing_in_b = sorted(keys_a - keys_b)

    conflicting_keys: Dict[str, Dict[str, Any]] = {}
    reconciled: Dict[str, Any] = {}

    matching_count = 0
    for key in sorted(all_keys):
        in_a = key in node_a
        in_b = key in node_b

        if in_a and in_b:
            if node_a[key] == node_b[key]:
                reconciled[key] = node_a[key]
                matching_count += 1
            else:
                conflicting_keys[key] = {"node_a": node_a[key], "node_b": node_b[key]}
                if strategy == "prefer_b":
                    reconciled[key] = node_b[key]
                else:
                    reconciled[key] = node_a[key]
        elif in_a:
            reconciled[key] = node_a[key]
        else:
            reconciled[key] = node_b[key]

    total = len(all_keys)
    if total == 0:
        tti_score = 1.0
        shi_score = 1.0
    else:
        # TTI: proportion of keys present in both nodes
        tti_score = round((len(keys_a & keys_b)) / total, 6)
        # SHI: proportion of keys with identical values across both nodes
        shi_score = round(matching_count / total, 6)

    delta = round(abs(tti_score - shi_score), 6)
    band, action = classify_delta(delta)

    audit_payload = {
        "session_id": session_id,
        "tti": tti_score,
        "shi": shi_score,
        "delta": delta,
        "reconciled": reconciled,
    }

    return DivergenceReport(
        session_id=session_id,
        timestamp_utc=datetime.now(timezone.utc).isoformat(),
        tti_score=tti_score,
        shi_score=shi_score,
        delta=delta,
        band=band,
        recommended_action=action,
        missing_in_a=missing_in_a,
        missing_in_b=missing_in_b,
        conflicting_keys=conflicting_keys,
        reconciled_state=reconciled,
        audit_hash=_compute_hash(audit_payload),
    )


if __name__ == "__main__":
    sample_a = {"region": "za-gauteng", "version": "1.2.0", "max_nodes": 10, "legacy_flag": True}
    sample_b = {"region": "za-gauteng", "version": "1.3.0", "max_nodes": 12, "new_mode": "active"}

    report = reconcile_states(sample_a, sample_b, strategy="prefer_b", session_id="UESP_DEMO_1054")
    print(json.dumps(asdict(report), indent=2))
