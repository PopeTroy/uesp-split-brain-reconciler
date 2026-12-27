import base64
import csv
import hashlib
import io
import json
import os
import tempfile
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

try:
    import requests  # type: ignore
except ImportError:  # pragma: no cover
    requests = None  # type: ignore

try:
    from src.moe_shards import parse_sections_across_moe  # type: ignore
except ImportError:  # pragma: no cover
    parse_sections_across_moe = None  # type: ignore

DEFAULT_CHAT_URL = "https://integrate.api.nvidia.com/v1/chat/completions"
DEFAULT_QWEN_MODEL = "qwen/qwen4-35b-a3b"
DEFAULT_PARSE_URL = "https://ai.api.nvidia.com/v1/retrieval/nvidia/nemotron-3.5-parse/parse"
SHARD_THRESHOLD_CHARS = 2400


def _maybe_shard_extracted_text(text: str, payload: Dict[str, Any]) -> Dict[str, Any]:
    """Route long extracted_text payloads through section-sharded MoE workers."""
    cleaned = (text or "").strip()
    if len(cleaned) <= SHARD_THRESHOLD_CHARS or parse_sections_across_moe is None:
        return payload

    try:
        sharded = parse_sections_across_moe(cleaned)
    except Exception as exc:  # noqa: BLE001
        payload["_moe_shard_error"] = f"{type(exc).__name__}: {exc}"
        return payload

    sections = sharded.get("sections") or []
    merged = str(sharded.get("merged_text") or "").strip()
    if sections:
        payload["_moe_sharded"] = True
        payload["_moe_subject"] = sharded.get("subject", "general")
        payload["_moe_sections"] = sections
        if sharded.get("errors"):
            payload["_moe_shard_errors"] = sharded["errors"]
        if merged:
            payload["sharded_extracted_text"] = merged
    elif sharded.get("skipped_reason"):
        payload["_moe_shard_skipped"] = sharded["skipped_reason"]
    return payload


def _local_pdf_text_fallback(pdf_bytes: bytes) -> str:
    """Fast local extraction for text-based PDFs before invoking vision OCR."""
    try:
        from pypdf import PdfReader  # type: ignore

        reader = PdfReader(io.BytesIO(pdf_bytes))
        pages = [(page.extract_text() or "").strip() for page in reader.pages]
        return "\n\n".join(p for p in pages if p).strip()
    except Exception:
        return ""


def _render_pdf_pages_to_png_base64(pdf_bytes: bytes, max_pages: int = 4) -> List[str]:
    """Optional page renderer for scanned PDFs; returns empty list if renderer is unavailable."""
    try:
        import pypdfium2 as pdfium  # type: ignore

        pdf = pdfium.PdfDocument(pdf_bytes)
        images: List[str] = []
        for idx in range(min(len(pdf), max_pages)):
            bitmap = pdf[idx].render(scale=1.5)
            pil_img = bitmap.to_pil()
            buf = io.BytesIO()
            pil_img.save(buf, format="PNG")
            images.append(base64.b64encode(buf.getvalue()).decode("ascii"))
        return images
    except Exception:
        return []


def parse_document_with_qwen(
    doc_bytes: bytes,
    filename: str = "document.pdf",
    mime_type: str = "application/pdf",
    api_key: Optional[str] = None,
    base_url: Optional[str] = None,
    model: Optional[str] = None,
    timeout: int = 90,
    retries: int = 2,
    enable_thinking: bool = False,
) -> Dict[str, Any]:
    """Parse PDFs/tables/images using local text first, then Qwen4-35B-A3B vision chat."""
    if mime_type == "application/pdf":
        local_text = _local_pdf_text_fallback(doc_bytes)
        if len(local_text) >= 40:
            return _maybe_shard_extracted_text(
                local_text,
                {
                    "extracted_text": local_text,
                    "_status": "ok_local_pypdf",
                    "_format": "pdf",
                    "_source_file": filename,
                },
            )
        b64_images = _render_pdf_pages_to_png_base64(doc_bytes)
        image_urls = [f"data:image/png;base64,{b64}" for b64 in b64_images]
    else:
        local_text = ""
        b64 = base64.b64encode(doc_bytes).decode("ascii")
        image_urls = [f"data:{mime_type};base64,{b64}"]

    key = (api_key or os.environ.get("NVIDIA_API_KEY", "")).strip()
    if not key:
        return _maybe_shard_extracted_text(
            local_text,
            {
                "extracted_text": local_text,
                "_status": "awaiting_nvidia_api_key",
                "_error": "No local text found and NVIDIA_API_KEY is not set.",
                "_format": mime_type,
                "_source_file": filename,
            },
        )

    if not image_urls:
        return _maybe_shard_extracted_text(
            local_text,
            {
                "extracted_text": local_text,
                "_status": "pdf_parse_error",
                "_error": "PDF has no extractable text and could not be rendered to images for Qwen.",
                "_format": "pdf",
                "_source_file": filename,
            },
        )

    chat_url = f"{(base_url or os.environ.get('NVIDIA_BASE_URL') or 'https://integrate.api.nvidia.com/v1').rstrip('/')}/chat/completions"
    chosen_model = (model or os.environ.get("NVIDIA_PARSE_MODEL") or DEFAULT_QWEN_MODEL).strip()

    content_blocks: List[Dict[str, Any]] = [
        {
            "type": "text",
            "text": (
                "Extract all text, headings, key-value metrics, and markdown tables faithfully "
                "from this document. Do not summarize or invent values."
            ),
        }
    ]
    for url in image_urls:
        content_blocks.append({"type": "image_url", "image_url": {"url": url}})

    payload: Dict[str, Any] = {
        "model": chosen_model,
        "messages": [{"role": "user", "content": content_blocks}],
        "max_tokens": 2048,
        "temperature": 0.2,
        "top_p": 1.0,
        "stream": False,
        "chat_template_kwargs": {"enable_thinking": enable_thinking},
    }
    headers = {
        "Authorization": f"Bearer {key}",
        "Content-Type": "application/json",
        "Accept": "application/json",
    }

    last_err = ""
    for attempt in range(retries + 1):
        try:
            if requests is not None:
                resp = requests.post(chat_url, headers=headers, json=payload, timeout=timeout)
                resp.raise_for_status()
                data = resp.json()
            else:
                req = urllib.request.Request(
                    chat_url,
                    data=json.dumps(payload).encode("utf-8"),
                    headers=headers,
                    method="POST",
                )
                with urllib.request.urlopen(req, timeout=timeout) as resp:
                    data = json.loads(resp.read().decode("utf-8"))
            msg = ((data.get("choices") or [{}])[0]).get("message") or {}
            extracted = str(msg.get("content") or "").strip()
            if extracted:
                return _maybe_shard_extracted_text(
                    extracted,
                    {
                        "extracted_text": extracted,
                        "_status": "ok_qwen_parse",
                        "_format": mime_type,
                        "_source_file": filename,
                    },
                )
            last_err = "Qwen returned empty message.content."
        except Exception as exc:  # noqa: BLE001
            last_err = f"{type(exc).__name__}: {exc}"
            if attempt < retries:
                time.sleep(2 ** attempt)

    return _maybe_shard_extracted_text(
        local_text,
        {
            "extracted_text": local_text,
            "_status": "qwen_parse_error",
            "_error": last_err,
            "_format": mime_type,
            "_source_file": filename,
        },
    )


def _normalize_url(raw_url: str) -> str:
    # Convert GitHub blob URLs to raw content URLs
    if "github.com/" in raw_url and "/blob/" in raw_url:
        return raw_url.replace("https://github.com/", "https://raw.githubusercontent.com/").replace("/blob/", "/")
    return raw_url


def _fetch_url(raw_url: str) -> Tuple[Dict[str, Any], str]:
    target_url = _normalize_url(raw_url)
    headers = {
        "User-Agent": "Mozilla/5.0 (compatible; UESP-Reconciler/1.0)",
        "Accept": "application/json, application/pdf, text/plain, */*",
    }
    token = os.environ.get("INGEST_AUTH_TOKEN", "").strip()
    if token:
        headers["Authorization"] = f"Bearer {token}"

    req = urllib.request.Request(target_url, headers=headers)
    try:
        with urllib.request.urlopen(req, timeout=30) as resp:
            content_type = (resp.headers.get("Content-Type") or "").lower()
            body_bytes = resp.read()
    except urllib.error.HTTPError as exc:
        err_msg = f"HTTP {exc.code} {exc.reason} fetching {target_url}"
        return (
            {
                "_source_url": target_url,
                "_status": f"http_{exc.code}",
                "_error": err_msg,
            },
            err_msg,
        )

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
                parsed_doc = parse_document_with_qwen(
                    doc_bytes=body_bytes,
                    filename=filename,
                    mime_type="application/pdf",
                    api_key=api_key,
                )
                extracted = str(parsed_doc.get("extracted_text") or "")
                status = str(parsed_doc.get("_status") or "")
                if extracted or status.startswith("ok_"):
                    record: Dict[str, Any] = {
                        "_source_url": target_url,
                        "_source_file": filename,
                        "_format": "pdf",
                        "_sha256": sha256,
                        "_status": status,
                        "extracted_text": extracted,
                    }
                    for k in (
                        "_moe_sharded",
                        "_moe_subject",
                        "_moe_sections",
                        "_moe_shard_errors",
                        "_moe_shard_error",
                        "_moe_shard_skipped",
                        "sharded_extracted_text",
                    ):
                        if k in parsed_doc:
                            record[k] = parsed_doc[k]
                    return (
                        record,
                        f"Parsed PDF from {target_url} via {status}.",
                    )
                err = str(parsed_doc.get("_error") or "Qwen PDF parse returned empty content.")
                return (
                    {
                        "_source_url": target_url,
                        "_source_file": filename,
                        "_format": "pdf",
                        "_sha256": sha256,
                        "_status": status or "pdf_parse_error",
                        "_error": err,
                    },
                    f"PDF parse failed for {target_url}: {err}",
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
            f"PDF fetched from {target_url} (set NVIDIA_API_KEY to parse via qwen/qwen4-35b-a3b).",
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
    """Parse an image or PDF via Qwen4-35B-A3B (preserving legacy helper signature)."""
    suffix = file_path.suffix.lower()
    mime = "application/pdf" if suffix == ".pdf" else "image/jpeg"
    if suffix == ".png":
        mime = "image/png"
    parsed_doc = parse_document_with_qwen(
        doc_bytes=file_path.read_bytes(),
        filename=file_path.name,
        mime_type=mime,
        api_key=api_key,
    )
    if parsed_doc.get("_error") and not parsed_doc.get("extracted_text"):
        raise RuntimeError(str(parsed_doc["_error"]))
    return str(parsed_doc.get("sharded_extracted_text") or parsed_doc.get("extracted_text", ""))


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
                f"Binary document '{path.name}' queued (set NVIDIA_API_KEY to parse via qwen/qwen4-35b-a3b).",
            )
        extracted = _parse_via_nvidia_nim(path, api_key)
        payload = _maybe_shard_extracted_text(
            extracted,
            {"_source_file": path.name, "extracted_text": extracted},
        )
        return payload, extracted

    text = path.read_text(encoding="utf-8", errors="replace")
    payload = _maybe_shard_extracted_text(
        text,
        {"_source_file": path.name, "extracted_text": text},
    )
    return payload, text
