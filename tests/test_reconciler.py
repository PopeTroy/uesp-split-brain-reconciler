# tests/test_reconciler.py
from src.reconciler import reconcile_states


def test_reconciler_produces_ugpe_and_rates():
    a = {"k1": 1, "k2": 2, "only_a": 1}
    b = {"k1": 1, "k2": 5, "only_b": 1}
    report = reconcile_states(a, b, strategy="prefer_b", t_seconds=1.0)

    assert 0.0 <= report.tti_score <= 1.0
    assert report.shi_score >= 0.0
    assert report.delta >= report.ugpe.delta_drift_tot == report.delta
    assert report.rates.dt_seconds == 1.0
    assert len(report.audit_hash) == 16
