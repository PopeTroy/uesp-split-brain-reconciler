import csv
import hashlib
import json
import os
import tempfile
import urllib.request
from pathlib import Path
from typing import Any, Dict, Tuple

DEFAULT_PARSE_URL = "https://ai.api.nvidia.com/v1/retrieval/nvidia/nemotron-3.5-parse/parse"


def _normalize_url(raw_url: str) -> str:
    # Convert GitHub blob URLs to raw content URLs
    if "github.com/" in raw_url and "/blob/" in raw_url:
        return raw_url.replace("https://github.com/", "https://raw.githubusercontent.com/").replace("/blob/", "/")
    return raw_url


def _fetch_url(raw_url: str) -> Tuple[Dict[str, Any], str]:
    target_url = _normalize_url(raw_url)
    req = urllib.request.Request(
        target_url,
        headers={"User-Agent": "UESP-Reconciler/1.0", "Accept": "application/json, application/pdf, text/plain, */*"},
    )
    with urllib.request.urlopen(req, timeout=30) as resp:
        content_type = (resp.headers.get("Content-Type") or "").lower()
        body_bytes = resp.read()

    is_pdf = (
        target_url.lower().endswith(".pdf")
        or "application/pdf" in content_type
        or body_bytes.startswith(b"%PDF-")
    )
    if is_pdf:
        sha256 = hashlib.sha256(body_bytes).hexdigest()
        filename = Path(target_url.split("?", 1)[0]).name or "remote.pdf"
        api_key = os.environ.get("NVIDIA_API_KEY", "").strip()
        if api_key:
            tmp_path: Path | None = None
            try:
                with tempfile.NamedTemporaryFile(suffix=".pdf", delete=False) as tmp:
                    tmp.write(body_bytes)
                    tmp_path = Path(tmp.name)
                extracted = _parse_via_nvidia_nim(tmp_path, api_key)
                return (
                    {
                        "_source_url": target_url,
                        "_source_file": filename,
                        "_format": "pdf",
                        "_sha256": sha256,
                        "extracted_text": extracted,
                    },
                    f"Parsed PDF from {target_url} via nemotron-3.5-parse.",
                )
            except Exception as exc:
                return (
                    {
                        "_source_url": target_url,
                        "_source_file": filename,
                        "_format": "pdf",
                        "_sha256": sha256,
                        "_status": "pdf_parse_error",
                        "_error": str(exc),
                    },
                    f"PDF parse failed for {target_url}: {exc}",
                )
            finally:
                if tmp_path is not None:
                    tmp_path.unlink(missing_ok=True)
        return (
            {
                "_source_url": target_url,
                "_source_file": filename,
                "_format": "pdf",
                "_sha256": sha256,
                "_status": "awaiting_nvidia_api_key",
            },
            f"PDF fetched from {target_url} (set NVIDIA_API_KEY to parse via nemotron-3.5-parse).",
        )

    text = body_bytes.decode("utf-8", errors="replace")

    try:
        parsed = json.loads(text)
        if isinstance(parsed, dict):
            return parsed, f"Fetched JSON object from {target_url}"
        return {"_items": parsed, "_source_url": target_url}, f"Fetched JSON list from {target_url}"
    except json.JSONDecodeError:
        return {"_source_url": target_url, "raw_text": text[:4000]}, f"Fetched non-JSON text from {target_url}"


def _parse_via_nvidia_nim(file_path: Path, api_key: str) -> str:
    """Send an image or single-page PDF to nvidia/nemotron-3.5-parse via multipart/form-data."""
    boundary = "----UESPBoundary7MA4YWxkTrZu0gW"
    mime = "application/pdf" if file_path.suffix.lower() == ".pdf" else "image/jpeg"
    if file_path.suffix.lower() == ".png":
        mime = "image/png"

    file_bytes = file_path.read_bytes()
    options_json = json.dumps({"decoding": {"max_output_tokens": 1024}})

    body = (
        f"--{boundary}\r\n"
        f'Content-Disposition: form-data; name="document"; filename="{file_path.name}"\r\n'
        f"Content-Type: {mime}\r\n\r\n"
    ).encode("utf-8") + file_bytes + (
        f"\r\n--{boundary}\r\n"
        f'Content-Disposition: form-data; name="options"\r\n'
        f"Content-Type: application/json\r\n\r\n"
        f"{options_json}\r\n"
        f"--{boundary}--\r\n"
    ).encode("utf-8")

    req = urllib.request.Request(
        os.environ.get("NVIDIA_PARSE_URL", DEFAULT_PARSE_URL),
        data=body,
        headers={
            "Authorization": f"Bearer {api_key}",
            "Accept": "application/json",
            "Content-Type": f"multipart/form-data; boundary={boundary}",
        },
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=45) as resp:
        result = json.loads(resp.read().decode("utf-8"))
        return str(result.get("content", result))


def _load_csv(file_path: Path) -> Dict[str, Any]:
    with file_path.open("r", encoding="utf-8-sig", newline="") as fh:
        rows = list(csv.DictReader(fh))
    state: Dict[str, Any] = {"_row_count": len(rows)}
    if rows:
        state["_columns"] = sorted(rows[0].keys())
        for idx, row in enumerate(rows[:25]):  # cap preview rows for clean diffing
            for k, v in row.items():
                state[f"row_{idx}.{k}"] = v
    return state


def _load_xlsx(file_path: Path) -> Dict[str, Any]:
    try:
        import openpyxl  # type: ignore
    except ImportError as exc:
        raise RuntimeError("Install openpyxl to parse .xlsx spreadsheets (pip install openpyxl).") from exc

    wb = openpyxl.load_workbook(file_path, data_only=True)
    state: Dict[str, Any] = {"_sheets": wb.sheetnames}
    for sheet_name in wb.sheetnames[:3]:
        ws = wb[sheet_name]
        rows = list(ws.iter_rows(values_only=True))
        state[f"{sheet_name}._row_count"] = len(rows)
        if not rows:
            continue
        headers = [str(h) if h is not None else f"col_{i}" for i, h in enumerate(rows[0])]
        for r_idx, row in enumerate(rows[1:26]):
            for c_idx, val in enumerate(row):
                key = headers[c_idx] if c_idx < len(headers) else f"col_{c_idx}"
                state[f"{sheet_name}.row_{r_idx}.{key}"] = val
    return state


def ingest_node_input(raw_input: str) -> Tuple[Dict[str, Any], str]:
    """
    Accepts inline JSON, HTTP/HTTPS URLs, OR a path to .json, .csv, .xlsx, .txt, .md, .pdf, .png, .jpg/.jpeg.
    Returns (normalized_state_dict, raw_extracted_text_summary).
    """
    cleaned = raw_input.strip()
    if cleaned.startswith(("https://", "http://")):
        return _fetch_url(cleaned)

    path = Path(cleaned)
    if not path.exists() or not path.is_file():
        parsed = json.loads(cleaned)
        return parsed, json.dumps(parsed)

    suffix = path.suffix.lower()
    if suffix == ".json":
        parsed = json.loads(path.read_text(encoding="utf-8"))
        return parsed, json.dumps(parsed)

    if suffix == ".csv":
        state = _load_csv(path)
        return state, f"CSV file '{path.name}' with {state['_row_count']} rows."

    if suffix == ".xlsx":
        state = _load_xlsx(path)
        return state, f"Excel workbook '{path.name}' with sheets {state['_sheets']}."

    if suffix in {".png", ".jpg", ".jpeg", ".pdf"}:
        api_key = os.environ.get("NVIDIA_API_KEY", "").strip()
        if not api_key:
            return (
                {"_source_file": path.name, "_status": "awaiting_nvidia_api_key"},
                f"Binary document '{path.name}' queued (set NVIDIA_API_KEY to parse via nemotron-3.5-parse).",
            )
        extracted = _parse_via_nvidia_nim(path, api_key)
        return {"_source_file": path.name, "extracted_text": extracted}, extracted

    text = path.read_text(encoding="utf-8", errors="replace")
    return {"_source_file": path.name, "extracted_text": text}, text
