import io
import json
import sys
import types
from typing import Any, Dict

import pytest

import src.ingestion as ingestion


def _make_fake_pypdf_module(extracted_pages):
    """Build a minimal stub for pypdf.PdfReader so tests do not require a real PDF binary."""

    class FakePage:
        def __init__(self, text: str) -> None:
            self._text = text

        def extract_text(self) -> str:
            return self._text

    class FakeReader:
        def __init__(self, _stream: io.BytesIO) -> None:
            self.pages = [FakePage(t) for t in extracted_pages]

    mod = types.ModuleType("pypdf")
    mod.PdfReader = FakeReader  # type: ignore[attr-defined]
    return mod


def test_ok_local_pypdf_skips_remote_call(monkeypatch: pytest.MonkeyPatch) -> None:
    long_text = (
        "Invoice #1042 — Subtotal: R12,500.00 | VAT (15%): R1,875.00 | Total: R14,375.00. "
        "Reconciled against ledger entry 88A with zero line-item discrepancy."
    )
    monkeypatch.setitem(sys.modules, "pypdf", _make_fake_pypdf_module([long_text]))
    monkeypatch.setattr(ingestion, "parse_sections_across_moe", None)
    monkeypatch.delenv("NVIDIA_API_KEY", raising=False)

    result = ingestion.parse_document_with_qwen(
        doc_bytes=b"%PDF-1.4 fake payload",
        filename="invoice.pdf",
        mime_type="application/pdf",
    )

    assert result["_status"] == "ok_local_pypdf"
    assert result["_format"] == "pdf"
    assert result["_source_file"] == "invoice.pdf"
    assert result["extracted_text"] == long_text


def test_missing_nvidia_api_key_for_image(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("NVIDIA_API_KEY", raising=False)
    monkeypatch.setattr(ingestion, "parse_sections_across_moe", None)

    result = ingestion.parse_document_with_qwen(
        doc_bytes=b"\x89PNG\r\n\x1a\nfake",
        filename="exhibit_a.png",
        mime_type="image/png",
        api_key="",
    )

    assert result["_status"] == "awaiting_nvidia_api_key"
    assert result["_format"] == "image/png"
    assert result["_source_file"] == "exhibit_a.png"
    assert result["extracted_text"] == ""
    assert "NVIDIA_API_KEY" in result["_error"]


def test_urllib_fallback_when_requests_is_none(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(ingestion, "requests", None)
    monkeypatch.setattr(ingestion, "parse_sections_across_moe", None)
    monkeypatch.setattr(ingestion, "_render_pdf_pages_to_png_base64", lambda _b, max_pages=4: ["AAAA"])
    monkeypatch.setitem(sys.modules, "pypdf", _make_fake_pypdf_module([""]))

    captured: Dict[str, Any] = {}
    response_body = json.dumps(
        {
            "choices": [
                {
                    "message": {
                        "content": "| Metric | Value |\n| --- | --- |\n| Total | 990.00 |",
                    }
                }
            ]
        }
    ).encode("utf-8")

    class FakeResponse:
        def __enter__(self) -> "FakeResponse":
            return self

        def __exit__(self, exc_type, exc, tb) -> bool:
            return False

        def read(self) -> bytes:
            return response_body

    def fake_urlopen(req, timeout=90):
        captured["url"] = req.full_url
        captured["method"] = req.get_method()
        captured["timeout"] = timeout
        captured["auth"] = req.headers.get("Authorization")
        captured["body"] = json.loads(req.data.decode("utf-8"))
        return FakeResponse()

    monkeypatch.setattr(ingestion.urllib.request, "urlopen", fake_urlopen)

    result = ingestion.parse_document_with_qwen(
        doc_bytes=b"%PDF-1.4 scanned",
        filename="scanned_audit.pdf",
        mime_type="application/pdf",
        api_key="nvapi-test-key",
        base_url="https://integrate.api.nvidia.com/v1",
        model="qwen/qwen4-35b-a3b",
        retries=0,
    )

    assert result["_status"] == "ok_qwen_parse"
    assert "990.00" in result["extracted_text"]
    assert captured["url"] == "https://integrate.api.nvidia.com/v1/chat/completions"
    assert captured["method"] == "POST"
    assert captured["auth"] == "Bearer nvapi-test-key"
    assert captured["body"]["model"] == "qwen/qwen4-35b-a3b"
    assert captured["body"]["chat_template_kwargs"] == {"enable_thinking": False}
