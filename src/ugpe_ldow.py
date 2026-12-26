import math
from dataclasses import dataclass
from typing import Any, Dict, List


def _sigmoid(x: float) -> float:
    if x >= 0:
        z = math.exp(-x)
        return 1.0 / (1.0 + z)
    z = math.exp(x)
    return z / (1.0 + z)


def _clamp(value: float, low: float, high: float) -> float:
    return max(low, min(high, value))


@dataclass
class UGPEResult:
    shi_curv: float
    psi_therm: float
    synthesis_a: float
    s_omega: float
    phi_newton: float
    phi_einstein: float
    kappa_q: float
    c_q: float
    g_ugpe_full: float
    delta_drift_tot: float
    alpha_eff: float
    overwrite_triggered: bool
    next_state: List[float]


def compute_psi_therm(telemetry: Dict[str, float], cfg: Dict[str, Any]) -> float:
    eps = float(cfg.get("eps", 1e-6))
    t_cfg = cfg["thermo"]
    p_cool = float(telemetry.get("p_cool", 0.0))
    gamma = float(telemetry.get("gamma", 0.0))
    c_ctl = float(telemetry.get("c_ctl", 0.0))

    term_cool = t_cfg["w_cool"] * (p_cool / (t_cfg["p_cool_max"] + eps))
    term_gamma = t_cfg["w_gamma"] * (gamma / (t_cfg["gamma_max"] + eps))
    term_ctl = t_cfg["w_ctl"] * (c_ctl / (t_cfg["c_ctl_max"] + eps))
    return max(0.0, term_cool + term_gamma + term_ctl)


def compute_shi_curv(
    telemetry: Dict[str, float], cfg: Dict[str, Any], kappa_q: float
) -> tuple[float, float]:
    eps = float(cfg.get("eps", 1e-6))
    t_cfg = cfg["thermo"]
    n = float(telemetry.get("nodes", 1.0))
    p = float(telemetry.get("protocols", 1.0))
    f = float(telemetry.get("filters", 1.0))
    t = float(telemetry.get("efficiency", 1.0))
    b = float(telemetry.get("bottlenecks", 0.0))
    c = float(telemetry.get("corruption", 0.0))

    psi_therm = compute_psi_therm(telemetry, cfg)
    numerator = n * p * f * t
    denominator = 1.0 + (b * c) + psi_therm + (t_cfg["w_kappa"] * abs(kappa_q)) + eps
    return max(0.0, numerator / denominator), psi_therm


def compute_synthesis_a(telemetry: Dict[str, float], cfg: Dict[str, Any]) -> float:
    eps = float(cfg.get("eps", 1e-6))
    s_cfg = cfg["synthesis"]
    bridge = float(telemetry.get("node_angel_sum", s_cfg["node_angel_sum"]))
    resistance = float(telemetry.get("demon_sin_sum", s_cfg["demon_sin_sum"]))
    church = float(telemetry.get("church_factor", s_cfg["church_factor"]))
    t_decay = float(telemetry.get("t_decay", s_cfg["t_decay"]))
    s_frag = float(telemetry.get("s_frag", s_cfg["s_frag"]))

    ratio = bridge / (resistance + math.e + eps)
    mod = church / ((t_decay * s_frag) + eps)
    return max(0.0, ratio * mod)


def compute_s_omega(
    tti: float, base_delta: float, telemetry: Dict[str, float], cfg: Dict[str, Any]
) -> float:
    eps = float(cfg.get("eps", 1e-6))
    tr_cfg = cfg["trajectory"]
    tau = float(telemetry.get("horizon_tau", tr_cfg["horizon_tau"]))
    steps = max(1, int(tr_cfg.get("steps", 16)))
    b_d = float(telemetry.get("b_d", tr_cfg["b_d"]))
    delta_s_r = float(telemetry.get("delta_s_r", tr_cfg["delta_s_r"]))

    dt = tau / steps
    integrand = (
        (1.0 / (b_d + (1.0 - _clamp(tti, 0.0, 1.0)) + eps))
        * (144000.0 / (abs(delta_s_r) + abs(base_delta) + eps))
    )
    # Bounded trapezoidal-style accumulation over horizon tau
    raw = integrand * tau * 0.5 * (steps / (steps + 1.0))
    return _clamp(math.tanh(raw / 1e5) * 8.0, -8.0, 8.0)


def compute_newton_factor(telemetry: Dict[str, float], cfg: Dict[str, Any]) -> tuple[float, float]:
    eps = float(cfg.get("eps", 1e-6))
    n_cfg = cfg["newton"]
    f_net = abs(float(telemetry.get("f_net", 0.0)))
    p_diss = abs(float(telemetry.get("p_diss", 0.0)))

    term_f = n_cfg["gamma_n"] * (f_net / (n_cfg["f_ref"] + eps))
    term_p = n_cfg["beta_n"] * (p_diss / (n_cfg["p_ref"] + eps))
    phi = 1.0 / (1.0 + term_f + term_p)
    return _clamp(phi, 1e-6, 1.0), f_net


def compute_einstein_factor(telemetry: Dict[str, float], cfg: Dict[str, Any]) -> float:
    eps = float(cfg.get("eps", 1e-6))
    e_cfg = cfg["einstein"]
    r_e = float(telemetry.get("r_e", 0.0))
    tr_t = float(telemetry.get("trace_t", 0.0))
    lam = float(e_cfg.get("lambda_cosmo", 0.0))
    kappa_e = float(e_cfg.get("kappa_e", 1.0))
    scale = float(e_cfg.get("s_scale", 10.0))

    residual = abs(r_e + lam - (kappa_e * tr_t))
    phi = math.exp(-e_cfg["alpha_e"] * (residual / (scale + eps)))
    return _clamp(phi, 1e-6, 1.0)


def compute_quantum_curvature(telemetry: Dict[str, float], cfg: Dict[str, Any]) -> tuple[float, float]:
    eps = float(cfg.get("eps", 1e-6))
    q_cfg = cfg["quantum"]
    r_q = float(telemetry.get("r_q", 0.0))
    gamma_phase = float(telemetry.get("gamma_phase", 0.0))

    arg = (q_cfg["beta_q"] * (r_q / (q_cfg["r_ref"] + eps))) + (q_cfg["beta_phi"] * gamma_phase)
    kappa_q = _clamp(math.tanh(arg), -0.999999, 0.999999)
    eta_q = _clamp(float(q_cfg.get("eta_q", 0.2)), 0.0, 0.99)
    c_q = max(1e-6, 1.0 + eta_q * kappa_q)
    return kappa_q, c_q


def compute_tti(overlap_ratio: float, phi_newton: float, phi_einstein: float) -> float:
    """Derived Threshold/Trajectory Index (TTI) bounded to [0, 1]."""
    return _clamp(0.5 * overlap_ratio + 0.25 * phi_newton + 0.25 * phi_einstein, 0.0, 1.0)


def evaluate_ugpe_ldow(
    overlap_ratio: float,
    base_delta: float,
    state_vec: List[float],
    target_vec: List[float],
    telemetry: Dict[str, float],
    cfg: Dict[str, Any],
) -> UGPEResult:
    eps = float(cfg.get("eps", 1e-6))
    kappa_q, c_q = compute_quantum_curvature(telemetry, cfg)
    shi_curv, psi_therm = compute_shi_curv(telemetry, cfg, kappa_q)
    synthesis_a = compute_synthesis_a(telemetry, cfg)
    phi_newton, f_net = compute_newton_factor(telemetry, cfg)
    phi_einstein = compute_einstein_factor(telemetry, cfg)

    tti = compute_tti(overlap_ratio, phi_newton, phi_einstein)
    s_omega = compute_s_omega(tti, base_delta, telemetry, cfg)

    tr_cfg = cfg["trajectory"]
    q_cfg = cfg["quantum"]
    n_cfg = cfg["newton"]
    ld_cfg = cfg["ldow"]

    sig_a = _sigmoid(math.log(synthesis_a + eps))
    g_ugpe_full = (
        shi_curv
        * sig_a
        * (1.0 + tr_cfg["lambda_omega"] * math.tanh(s_omega))
        * phi_newton
        * phi_einstein
        * c_q
    )

    delta_drift_tot = (
        base_delta
        + n_cfg["lambda_n"] * (f_net / (n_cfg["f_ref"] + eps))
        + q_cfg["lambda_kappa"] * abs(kappa_q)
    )

    overwrite_triggered = (g_ugpe_full < ld_cfg["tau_ugpe"]) or (delta_drift_tot > ld_cfg["delta_max"])

    alpha_eff = _clamp(
        ld_cfg["alpha_base"]
        * ld_cfg["gamma_safe"]
        * phi_newton
        * phi_einstein
        * (1.0 - q_cfg["mu_kappa"] * abs(kappa_q)),
        0.0,
        1.0,
    )

    # Align vector lengths safely for guarded LDOW transition
    n_dim = max(len(state_vec), len(target_vec))
    next_state: List[float] = []
    for i in range(n_dim):
        x_i = state_vec[i] if i < len(state_vec) else 0.0
        t_i = target_vec[i] if i < len(target_vec) else x_i
        if overwrite_triggered:
            x_next = (1.0 - alpha_eff) * x_i + alpha_eff * t_i
        else:
            x_next = x_i
        next_state.append(round(x_next, 6))

    return UGPEResult(
        shi_curv=round(shi_curv, 6),
        psi_therm=round(psi_therm, 6),
        synthesis_a=round(synthesis_a, 6),
        s_omega=round(s_omega, 6),
        phi_newton=round(phi_newton, 6),
        phi_einstein=round(phi_einstein, 6),
        kappa_q=round(kappa_q, 6),
        c_q=round(c_q, 6),
        g_ugpe_full=round(g_ugpe_full, 6),
        delta_drift_tot=round(delta_drift_tot, 6),
        alpha_eff=round(alpha_eff, 6),
        overwrite_triggered=overwrite_triggered,
        next_state=next_state,
    )
