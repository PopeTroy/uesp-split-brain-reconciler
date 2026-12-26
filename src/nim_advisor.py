import json
import os
import urllib.error
import urllib.request
from dataclasses import asdict
from typing import Any, Dict, Optional

DEFAULT_BASE_URL = "https://integrate.api.nvidia.com/v1"
DEFAULT_REASONING_MODEL = "nvidia/nemotron-3.5-super-vl-120b-a12b"
DEFAULT_EXTRACTION_MODEL = "nvidia/nemotron-3.5-bolt-e4b"
DEFAULT_EMBED_MODEL = "nvidia/nemotron-3.5-embed-1b"
DEFAULT_DECISION_MODEL = "nvidia/nemotron-3.5-decision-8b"
DEFAULT_DECIDER_MODEL = "perplexity-ai/pplx-decider-v1.3"
DEFAULT_RERANK_URL = "https://ai.api.nvidia.com/v1/retrieval/nvidia/nemotron-3.5-rerank-1b/reranking"
DEFAULT_PARSE_URL = "https://ai.api.nvidia.com/v1/retrieval/nvidia/nemotron-3.5-parse/parse"

PARAMETER_INJECTION_PROMPT = """You are a principal systems architect normalizing two arbitrary subject inputs (Node A and Node B) for a UESP/PRCE Split-Brain Reconciliation diagnostic.

Inputs may be JSON configs, CSV/Excel spreadsheets, PDF text, or OCR output from images.

NODE A ({label_a}):
{content_a}

NODE B ({label_b}):
{content_b}

DOMAIN CONTEXT: {domain_context}

Return a single valid JSON object with EXACTLY these keys:
{{
  "node_a_params": {{"<canonical_metric_or_field>": <number_or_string>}},
  "node_b_params": {{"<canonical_metric_or_field>": <number_or_string>}},
  "direct_comparisons": [
    {{
      "parameter": "<canonical_metric_or_field>",
      "node_a_value": "<value>",
      "node_b_value": "<value>",
      "delta_direction": "higher_in_a | higher_in_b | equal | incompatible",
      "impact": "<one-sentence technical or operational impact>"
    }}
  ],
  "missing_in_a": ["<param>"],
  "missing_in_b": ["<param>"],
  "suggested_telemetry": {{
    "nodes": 1.0,
    "protocols": 1.0,
    "filters": 1.0,
    "efficiency": 1.0,
    "bottlenecks": 0.0,
    "corruption": 0.0
  }}
}}

Rules:
- Align synonymous labels across Node A and Node B to the SAME canonical key name (e.g., "Revenue" and "Total Sales" -> "total_revenue").
- Preserve exact numeric values and units. Do not invent values that are absent from the source; put absent keys in missing_in_a or missing_in_b.
- Respond with JSON only."""


def _resolve_base_url(base_url: Optional[str]) -> str:
    env_base = (os.environ.get("NVIDIA_BASE_URL") or "").strip()
    resolved = (base_url or "").strip() or env_base or DEFAULT_BASE_URL
    return resolved.rstrip("/")


def _extract_message_text(data: Dict[str, Any]) -> tuple[str, Optional[str]]:
    choices = data.get("choices") or []
    message = (choices[0].get("message") if choices else None) or {}
    content = message.get("content")
    if isinstance(content, str) and content.strip():
        return content.strip(), None
    for key in ("reasoning_content", "reasoning"):
        fallback = message.get(key)
        if isinstance(fallback, str) and fallback.strip():
            return fallback.strip(), f"Used {key} fallback because message.content was empty/null."
    return "", "Model returned empty/null content and no reasoning text."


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


def _post_json(url: str, api_key: str, payload: Dict[str, Any], timeout: int = 30) -> Dict[str, Any]:
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
            "Accept": "application/json",
        },
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def request_nim_advisory(
    report: Any,
    node_a_label: str = "Node A",
    node_b_label: str = "Node B",
    domain_context: str = "General state reconciliation",
    api_key: Optional[str] = None,
    base_url: Optional[str] = None,
    model: Optional[str] = None,
    reasoning_effort: Optional[str] = None,
    timeout: int = 30,
) -> Dict[str, Any]:
    key = (api_key or os.environ.get("NVIDIA_API_KEY", "")).strip()
    url_base = _resolve_base_url(base_url)
    chosen_model = (
        model
        or os.environ.get("NVIDIA_MODEL")
        or os.environ.get("NVIDIA_REASONING_MODEL")
        or DEFAULT_REASONING_MODEL
    )
    effort = reasoning_effort or os.environ.get("NVIDIA_REASONING_EFFORT", "high")

    if not key:
        return {
            "status": "skipped",
            "model": chosen_model,
            "reason": "NVIDIA_API_KEY is not set in environment variables or GitHub Secrets.",
            "advisory": None,
        }

    prompt = _build_prompt(report, node_a_label, node_b_label, domain_context)
    body: Dict[str, Any] = {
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
        "temperature": 1.0 if "inkling" in chosen_model else 0.25,
        "top_p": 1.0,
        "max_tokens": 1024,
        "stream": False,
    }
    if "inkling" in chosen_model and effort:
        body["reasoning_effort"] = effort
    if "nemotron-3.5" in chosen_model:
        body["chat_template_kwargs"] = {"enable_thinking": True}

    try:
        data = _post_json(f"{url_base}/chat/completions", key, body, timeout=timeout)
        content, warning = _extract_message_text(data)
        if not content:
            return {"status": "error", "model": chosen_model, "reason": warning, "advisory": None}
        result = {"status": "ok", "model": chosen_model, "advisory": content}
        if warning:
            result["warning"] = warning
        return result
    except urllib.error.HTTPError as exc:
        err_body = exc.read().decode("utf-8", errors="replace")
        return {"status": "error", "model": chosen_model, "reason": f"HTTP {exc.code}: {err_body}", "advisory": None}
    except Exception as exc:  # noqa: BLE001
        return {"status": "error", "model": chosen_model, "reason": str(exc), "advisory": None}


def request_nim_decision_gate(
    report: Any,
    api_key: Optional[str] = None,
    base_url: Optional[str] = None,
    model: Optional[str] = None,
    endpoint_path: str = "/systemone",
    timeout: int = 30,
) -> Dict[str, Any]:
    """Optional SystemOne / decider check before applying an LDOW overwrite."""
    key = (api_key or os.environ.get("NVIDIA_API_KEY", "")).strip()
    url_base = _resolve_base_url(base_url)
    chosen_model = model or os.environ.get("NVIDIA_DECISION_MODEL", DEFAULT_DECISION_MODEL)

    if not key:
        return {"status": "skipped", "model": chosen_model, "reason": "NVIDIA_API_KEY is not set."}

    payload_dict = asdict(report) if hasattr(report, "__dataclass_fields__") else report
    state_summary = (
        f"Session={payload_dict.get('session_id')} band={payload_dict.get('band')} "
        f"delta={payload_dict.get('delta')} overwrite_triggered={payload_dict.get('ugpe', {}).get('overwrite_triggered')}"
    )
    body = {
        "model": chosen_model,
        "state": f"Task: reconcile Node A and Node B.\nProposed action: apply LDOW state overwrite.\n{state_summary}",
        "questions": {
            "safe_to_run": {
                "type": "noul",
                "instructions": "Is this LDOW reconciliation safe to apply automatically?",
                "criteria": {
                    "true": "Bounded drift with verified rollback/audit hash.",
                    "false": "Unbounded drift or high-risk destructive overwrite.",
                },
            }
        },
    }
    try:
        data = _post_json(f"{url_base}{endpoint_path}", key, body, timeout=timeout)
        return {"status": "ok", "model": chosen_model, "decision": data}
    except Exception as exc:  # noqa: BLE001
        return {"status": "error", "model": chosen_model, "reason": str(exc)}
