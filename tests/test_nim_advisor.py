from src.nim_advisor import _build_prompt, request_nim_advisory
from src.reconciler import reconcile_states


def test_nim_skips_cleanly_without_key(monkeypatch):
    monkeypatch.delenv("NVIDIA_API_KEY", raising=False)
    report = reconcile_states({"a": 1}, {"a": 2})
    res = request_nim_advisory(report, node_a_label="Prod", node_b_label="Staging")
    assert res["status"] == "skipped"
    assert res["advisory"] is None


def test_nim_prompt_contains_labels_and_metrics():
    report = reconcile_states({"temp": 20}, {"temp": 25})
    prompt = _build_prompt(report, "Alpha", "Beta", "Thermal control")
    assert "Alpha" in prompt
    assert "Beta" in prompt
    assert "Thermal control" in prompt
    assert "shi_curv" in prompt
