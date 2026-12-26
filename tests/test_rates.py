# tests/test_rates.py
from src.rates import Snapshot, compute_rates


def test_rates_restoration_and_decay():
    prev = Snapshot(t_seconds=0.0, shi=0.80, tti=0.70, delta=0.40, state_vec=[1.0, 2.0])
    mid = Snapshot(t_seconds=2.0, shi=0.60, tti=0.65, delta=0.50, state_vec=[3.0, 2.0])
    post = Snapshot(t_seconds=4.0, shi=0.90, tti=0.85, delta=0.10, state_vec=[3.0, 2.0])

    decay_rates = compute_rates(prev, mid)
    assert decay_rates.speed_of_decay == 0.1
    assert decay_rates.speed_of_restoration == 0.0
    assert decay_rates.speed_of_delta == 0.05
    assert decay_rates.speed_of_change == 1.0

    restore_rates = compute_rates(mid, post)
    assert restore_rates.speed_of_restoration == 0.15
    assert restore_rates.speed_of_decay == 0.0
    assert restore_rates.speed_of_delta == -0.2
