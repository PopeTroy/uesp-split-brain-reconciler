from src.reconciler import reconcile_states


def test_identical_states_zero_delta():
    state = {"a": 1, "b": 2}
    report = reconcile_states(state, state)
    assert report.delta == 0.0
    assert report.band == "LOW_DRIFT"
    assert report.conflicting_keys == {}


def test_split_brain_conflict_detection():
    a = {"k1": "v1", "k2": "old", "only_a": True}
    b = {"k1": "v1", "k2": "new", "only_b": True}
    report = reconcile_states(a, b, strategy="prefer_b")

    assert report.missing_in_a == ["only_b"]
    assert report.missing_in_b == ["only_a"]
    assert "k2" in report.conflicting_keys
    assert report.reconciled_state["k2"] == "new"
    assert report.delta > 0.0
