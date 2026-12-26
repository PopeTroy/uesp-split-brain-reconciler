import json
import os
import urllib.error
import urllib.request
from dataclasses import asdict
from typing import Any, Dict, Optional

DEFAULT_BASE_URL = "https://integrate.api.nvidia.com/v1"
DEFAULT_MODEL = "nvidia/llama-3.1-nemotron-70b-instruct"


def _build_prompt(report: Any, node_a_label: str, node_b_label: str, domain_context: str) -> str:
    payload = asdict(report) if hasattr(report, "__dataclass_fields__") else report
    return (
        f"You are a principal systems architect and PhD-level reliability theorist reviewing a "
        f"UESP/PRCE Split-Brain Reconciliation diagnostic between '{node_a_label}' (Node A) and "
        f"'{node_b_label}' (Node B).\n"
        f"Domain context: {domain_context}\n\n"
        f"Calculated telemetry JSON:\n{json.dumps(payload, indent=2)}\n\n"
        f"Write EXACTLY 2 to 3 rigorous, PhD-quality paragraphs that:\n"
        f"1. Diagnose the structural divergence between Node A and Node B using SHI_curv, TTI, "
        f"delta_drift_tot, G_UGPE_full, and the kinematic rates (speed_of_delta, speed_of_change, "
        f"speed_of_restoration, speed_of_decay).\n"
        f"2. Evaluate whether the guarded LDOW transition (overwrite_triggered and alpha_eff) is "
        f"thermodynamically, classically, and geometrically safe.\n"
        f"3. Provide concrete, prioritized architectural advice and next steps tailored to the "
        f"domain context."
    )


def request_nim_advisory(
    report: Any,
    node_a_label: str = "Node A",
    node_b_label: str = "Node B",
    domain_context: str = "General state reconciliation",
    api_key: Optional[str] = None,
    base_url: Optional[str] = None,
    model: Optional[str] = None,
    timeout: int = 30,
) -> Dict[str, Any]:
    """
    Send calculated UESP/PRCE telemetry to NVIDIA NIM Microservices for a
    2-3 paragraph PhD-level diagnostic review.

    Reads NVIDIA_API_KEY, NVIDIA_BASE_URL, and NVIDIA_MODEL from environment
    variables (or GitHub Actions secrets).
    """
    key = api_key or os.environ.get("NVIDIA_API_KEY", "").strip()
    url_base = (base_url or os.environ.get("NVIDIA_BASE_URL", DEFAULT_BASE_URL)).rstrip("/")
    chosen_model = model or os.environ.get("NVIDIA_MODEL", DEFAULT_MODEL)

    if not key:
        return {
            "status": "skipped",
            "model": chosen_model,
            "reason": "NVIDIA_API_KEY is not set in environment variables or GitHub Secrets.",
            "advisory": None,
        }

    prompt = _build_prompt(report, node_a_label, node_b_label, domain_context)
    endpoint = f"{url_base}/chat/completions"
    body = {
        "model": chosen_model,
        "messages": [
            {
                "role": "system",
                "content": (
                    "You are an expert systems diagnostics advisor. Respond in exactly 2 to 3 "
                    "dense, clear, PhD-quality paragraphs. Do not use bullet lists."
                ),
            },
            {"role": "user", "content": prompt},
        ],
        "temperature": 0.25,
        "max_tokens": 700,
    }

    req = urllib.request.Request(
        endpoint,
        data=json.dumps(body).encode("utf-8"),
        headers={
            "Authorization": f"Bearer {key}",
            "Content-Type": "application/json",
            "Accept": "application/json",
        },
        method="POST",
    )

    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            data = json.loads(resp.read().decode("utf-8"))
            content = data["choices"][0]["message"]["content"].strip()
            return {
                "status": "ok",
                "model": chosen_model,
                "advisory": content,
            }
    except urllib.error.HTTPError as exc:
        err_body = exc.read().decode("utf-8", errors="replace")
        return {
            "status": "error",
            "model": chosen_model,
            "reason": f"HTTP {exc.code}: {err_body}",
            "advisory": None,
        }
    except Exception as exc:  # noqa: BLE001
        return {
            "status": "error",
            "model": chosen_model,
            "reason": str(exc),
            "advisory": None,
        }
