import math
from dataclasses import dataclass
from typing import List, Optional


@dataclass
class Snapshot:
    t_seconds: float
    shi: float
    tti: float
    delta: float
    state_vec: List[float]


@dataclass
class RateMetrics:
    dt_seconds: float
    speed_of_delta: float
    speed_of_change: float
    speed_of_restoration: float
    speed_of_decay: float


def _euclidean_distance(a: List[float], b: List[float]) -> float:
    n = max(len(a), len(b))
    total = 0.0
    for i in range(n):
        va = a[i] if i < len(a) else 0.0
        vb = b[i] if i < len(b) else 0.0
        diff = va - vb
        total += diff * diff
    return math.sqrt(total)


def compute_rates(
    previous: Optional[Snapshot],
    current: Snapshot,
    min_dt: float = 1e-3,
) -> RateMetrics:
    if previous is None:
        initial_dt = round(max(0.0, current.t_seconds), 6)
        return RateMetrics(
            dt_seconds=initial_dt,
            speed_of_delta=0.0,
            speed_of_change=0.0,
            speed_of_restoration=0.0,
            speed_of_decay=0.0,
        )

    dt = max(min_dt, current.t_seconds - previous.t_seconds)
    speed_of_delta = (current.delta - previous.delta) / dt
    speed_of_change = _euclidean_distance(current.state_vec, previous.state_vec) / dt

    d_shi = current.shi - previous.shi
    speed_of_restoration = max(0.0, d_shi / dt)
    speed_of_decay = max(0.0, -d_shi / dt)

    return RateMetrics(
        dt_seconds=round(dt, 6),
        speed_of_delta=round(speed_of_delta, 6),
        speed_of_change=round(speed_of_change, 6),
        speed_of_restoration=round(speed_of_restoration, 6),
        speed_of_decay=round(speed_of_decay, 6),
    )
