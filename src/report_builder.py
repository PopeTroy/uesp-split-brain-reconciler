import json
import re
import sys
from pathlib import Path
from typing import Any, Dict, List

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.platypus import Image as RLImage, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

PURPLE = colors.HexColor("#7851A9")
NEON_PURPLE = colors.HexColor("#BC13FE")
LIGHT_BG = colors.HexColor("#F7F3FC")
DARK_TEXT = colors.HexColor("#161224")
MUTED_TEXT = colors.HexColor("#5A5270")
GRID_COLOR = colors.HexColor("#D8CCF0")


def _truncate(val: Any, limit: int = 160) -> str:
    text = str(val)
    if text.startswith("%PDF-"):
        return "[Raw PDF binary omitted — enable parser for extracted content]"
    return text if len(text) <= limit else text[: limit - 3] + "..."


def _sanitize_advisory(text: str) -> str:
    """Strip scratchpad/thinking preambles and meta-outlines emitted by reasoning models."""
    cleaned = text.strip()
    if not cleaned:
        return cleaned

    markers = [
        r"(?im)^structure:\s*paragraph\s*1\b.*",
        r"(?im)^check constraints:.*",
        r"(?im)^let'?s write \d+ paragraphs.*",
    ]
    for pattern in markers:
        cleaned = re.sub(pattern, "", cleaned).strip()

    lines = cleaned.splitlines()
    filtered: List[str] = []
    skip_prefixes = (
        "the user wants ",
        "i need to act as ",
        "key telemetry to use:",
        "key telemetry data:",
        "tasks:",
        "constraints:",
        "paragraph 1:",
        "paragraph 2:",
        "paragraph 3:",
        "let me draft ",
    )
    for ln in lines:
        low = ln.strip().lower()
        if any(low.startswith(p) for p in skip_prefixes):
            continue
        if low.startswith("- ") and (":" in low[:40] or "shi_curv" in low or "tti_score" in low):
            continue
        filtered.append(ln)

    result = "\n".join(filtered).strip()
    return result or text.strip()


def _load_report(json_path: Path) -> Dict[str, Any]:
    if not json_path.exists():
        return {
            "diagnostic": {
                "session_id": "MISSING_REPORT",
                "band": "PARSE_ERROR",
                "recommended_action": "INSPECT_UPSTREAM_CLI",
                "audit_hash": "0000000000000000",
                "ugpe": {},
                "rates": {},
                "conflicting_keys": {},
            },
            "nim_advisory": {
                "status": "error",
                "model": "N/A",
                "reason": f"Report file not found: {json_path}",
            },
        }

    raw = json_path.read_text(encoding="utf-8-sig").strip()
    if not raw:
        return {
            "diagnostic": {
                "session_id": "EMPTY_REPORT",
                "band": "PARSE_ERROR",
                "recommended_action": "INSPECT_UPSTREAM_CLI",
                "audit_hash": "0000000000000000",
                "ugpe": {},
                "rates": {},
                "conflicting_keys": {},
            },
            "nim_advisory": {
                "status": "error",
                "model": "N/A",
                "reason": f"Report JSON was empty (0 bytes): {json_path}",
            },
        }

    try:
        return json.loads(raw)
    except json.JSONDecodeError as exc:
        return {
            "diagnostic": {
                "session_id": "INVALID_JSON",
                "band": "PARSE_ERROR",
                "recommended_action": "INSPECT_UPSTREAM_CLI",
                "audit_hash": "0000000000000000",
                "ugpe": {},
                "rates": {},
                "conflicting_keys": {},
            },
            "nim_advisory": {
                "status": "error",
                "model": "N/A",
                "reason": f"Invalid JSON in {json_path}: {exc} | Head: {raw[:200]!r}",
            },
        }


def _styled_table(data: List[List[str]], col_widths: List[float]) -> Table:
    tbl = Table(data, colWidths=col_widths, repeatRows=1)
    tbl.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), PURPLE),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("FONTSIZE", (0, 0), (-1, 0), 9),
                ("BOTTOMPADDING", (0, 0), (-1, 0), 7),
                ("TOPPADDING", (0, 0), (-1, 0), 7),
                ("BACKGROUND", (0, 1), (-1, -1), colors.white),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, LIGHT_BG]),
                ("TEXTCOLOR", (0, 1), (-1, -1), DARK_TEXT),
                ("FONTNAME", (0, 1), (-1, -1), "Helvetica"),
                ("FONTSIZE", (0, 1), (-1, -1), 8.5),
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
                ("GRID", (0, 0), (-1, -1), 0.5, GRID_COLOR),
                ("LEFTPADDING", (0, 0), (-1, -1), 6),
                ("RIGHTPADDING", (0, 0), (-1, -1), 6),
                ("TOPPADDING", (0, 1), (-1, -1), 5),
                ("BOTTOMPADDING", (0, 1), (-1, -1), 5),
            ]
        )
    )
    return tbl


def build_pdf(report: Dict[str, Any], out_path: Path) -> None:
    diag = report.get("diagnostic", report)
    ugpe = diag.get("ugpe", {})
    rates = diag.get("rates", {})
    conflicts = diag.get("conflicting_keys", {})
    nim = report.get("nim_advisory", {})

    doc = SimpleDocTemplate(
        str(out_path),
        pagesize=A4,
        leftMargin=16 * mm,
        rightMargin=16 * mm,
        topMargin=16 * mm,
        bottomMargin=16 * mm,
    )

    styles = getSampleStyleSheet()
    title_style = ParagraphStyle(
        "SCPTitle", parent=styles["Heading1"], textColor=PURPLE, fontSize=18, spaceAfter=4
    )
    sub_style = ParagraphStyle(
        "SCPSub", parent=styles["Normal"], textColor=MUTED_TEXT, fontSize=9, spaceAfter=12
    )
    h2_style = ParagraphStyle(
        "SCPH2", parent=styles["Heading2"], textColor=DARK_TEXT, fontSize=12, spaceBefore=12, spaceAfter=6
    )
    body_style = ParagraphStyle(
        "SCPBody", parent=styles["Normal"], textColor=DARK_TEXT, fontSize=9, leading=13
    )

    story: List[Any] = [
        Paragraph("SplitCheck Pro — Reconciliation Audit Report", title_style),
        Paragraph(
            f"Celsius Technology &amp; Media Group  |  Session: <b>{diag.get('session_id', 'N/A')}</b>  |  "
            f"UTC: {diag.get('timestamp_utc', 'N/A')}  |  Audit Hash: <b>{diag.get('audit_hash', 'N/A')}</b>",
            sub_style,
        ),
    ]

    # 1. Executive Summary Table
    story.append(Paragraph("1. Executive Diagnostic Summary", h2_style))
    summary_rows = [
        ["Metric", "Value", "Metric", "Value"],
        ["Drift Band", str(diag.get("band", "N/A")), "Recommended Action", str(diag.get("recommended_action", "N/A"))],
        ["Overlap Ratio", str(diag.get("overlap_ratio", "N/A")), "Total Drift (Delta)", str(diag.get("delta", "N/A"))],
        ["SHI Score", str(diag.get("shi_score", "N/A")), "TTI Score", str(diag.get("tti_score", "N/A"))],
        ["Missing in A", str(len(diag.get("missing_in_a", []))), "Missing in B", str(len(diag.get("missing_in_b", [])))],
        ["Conflicting Keys", str(len(conflicts)), "Overwrite Triggered", str(ugpe.get("overwrite_triggered", "N/A"))],
    ]
    story.append(_styled_table(summary_rows, [38 * mm, 51 * mm, 40 * mm, 49 * mm]))

    # 2. UGPE / LDOW Telemetry Table
    story.append(Paragraph("2. UESP/PRCE &amp; UGPE/LDOW Telemetry", h2_style))
    ugpe_rows = [["Parameter", "Value", "Parameter", "Value"]]
    keys = [
        ("shi_curv", "tti_score"),
        ("psi_therm", "synthesis_a"),
        ("s_omega", "phi_newton"),
        ("phi_einstein", "kappa_q"),
        ("c_q", "g_ugpe_full"),
        ("delta_drift_tot", "alpha_eff"),
    ]
    for left_k, right_k in keys:
        ugpe_rows.append([left_k, str(ugpe.get(left_k, "N/A")), right_k, str(ugpe.get(right_k, "N/A"))])
    story.append(_styled_table(ugpe_rows, [40 * mm, 49 * mm, 40 * mm, 49 * mm]))

    # 3. Kinematic Rates
    story.append(Paragraph("3. Kinematic Transition Rates", h2_style))
    rate_rows = [
        ["dt (seconds)", "Speed of Delta", "Speed of Change", "Restoration", "Decay"],
        [
            str(rates.get("dt_seconds", 0.0)),
            str(rates.get("speed_of_delta", 0.0)),
            str(rates.get("speed_of_change", 0.0)),
            str(rates.get("speed_of_restoration", 0.0)),
            str(rates.get("speed_of_decay", 0.0)),
        ],
    ]
    story.append(_styled_table(rate_rows, [30 * mm, 37 * mm, 37 * mm, 37 * mm, 37 * mm]))

    # 4. Conflicting Keys Table
    story.append(Paragraph("4. Key-Level Conflicts", h2_style))
    if conflicts:
        conflict_rows = [["Key", "Node A", "Node B"]]
        for k, pair in list(conflicts.items())[:20]:
            conflict_rows.append(
                [
                    Paragraph(k, body_style),
                    Paragraph(_truncate(pair.get("node_a", "")), body_style),
                    Paragraph(_truncate(pair.get("node_b", "")), body_style),
                ]
            )
        story.append(_styled_table(conflict_rows, [34 * mm, 72 * mm, 72 * mm]))
    else:
        story.append(Paragraph("No conflicting keys detected between Node A and Node B.", body_style))

    # 4b. Forensic Exhibits
    exhibits = report.get("exhibits", [])
    if exhibits:
        story.append(Paragraph("4b. Forensic Exhibits (Side-by-Side &amp; Pixel Diff)", h2_style))
        for ex in exhibits:
            sbs_path = Path(ex.get("side_by_side_path", ""))
            if sbs_path.exists():
                story.append(
                    Paragraph(
                        f"<b>{ex.get('label', 'Exhibit')}</b> — Page {int(ex.get('page_index', 0)) + 1} "
                        f"| Pixel Drift: {float(ex.get('diff_pixel_ratio', 0.0)) * 100:.2f}% "
                        f"| Exhibit A SHA-256: {str(ex.get('sha256', {}).get('exhibit_a', ''))[:16]}...",
                        body_style,
                    )
                )
                story.append(RLImage(str(sbs_path), width=178 * mm, height=70 * mm, kind="proportional"))
                story.append(Spacer(1, 6))

    # 4c. Orchestration Models Registry (Parsing & Advisory)
    models_used = report.get("models_used", {})
    if models_used:
        story.append(Paragraph("4c. Parsing &amp; Report Orchestration Models", h2_style))
        model_rows = [["Role / Lane", "Model / Endpoint"]]
        for role, model_id in models_used.items():
            model_rows.append([str(role), str(model_id)])
        story.append(_styled_table(model_rows, [64 * mm, 114 * mm]))

    # 5. NVIDIA NIM Advisory
    story.append(Paragraph("5. PhD-Level AI Advisory (NVIDIA NIM)", h2_style))
    if nim:
        status = nim.get("status", "unknown")
        model = nim.get("model", "N/A")
        raw_advisory = nim.get("advisory") or nim.get("reason") or "No advisory text returned."
        advisory = _sanitize_advisory(str(raw_advisory)) if nim.get("advisory") else str(raw_advisory)
        story.append(Paragraph(f"<b>Status:</b> {status}  |  <b>Model:</b> {model}", body_style))
        story.append(Spacer(1, 4))
        story.append(Paragraph(advisory.replace("\n", "<br/>"), body_style))
    else:
        story.append(Paragraph("AI advisory was not requested for this run.", body_style))

    story.append(Spacer(1, 14))
    story.append(
        Paragraph(
            "POPIA Notice: Core deterministic reconciliation executes locally. Only minimal diagnostic summaries "
            "are sent to external AI advisory endpoints when enabled. Generated by SplitCheck Pro — Celsius Technology &amp; Media Group.",
            sub_style,
        )
    )
    doc.build(story)


def build_docx(report: Dict[str, Any], out_path: Path) -> None:
    from docx import Document  # type: ignore
    from docx.shared import Pt, RGBColor

    diag = report.get("diagnostic", report)
    ugpe = diag.get("ugpe", {})
    rates = diag.get("rates", {})
    conflicts = diag.get("conflicting_keys", {})
    nim = report.get("nim_advisory", {})

    doc = Document()
    title = doc.add_heading("SplitCheck Pro — Reconciliation Audit Report", level=0)
    for run in title.runs:
        run.font.color.rgb = RGBColor(0x78, 0x51, 0xA9)

    meta = doc.add_paragraph(
        f"Celsius Technology & Media Group  |  Session: {diag.get('session_id', 'N/A')}  |  "
        f"UTC: {diag.get('timestamp_utc', 'N/A')}  |  Audit Hash: {diag.get('audit_hash', 'N/A')}"
    )
    meta.runs[0].font.size = Pt(9)

    doc.add_heading("1. Executive Diagnostic Summary", level=1)
    t1 = doc.add_table(rows=1, cols=4)
    t1.style = "Table Grid"
    for i, h in enumerate(["Metric", "Value", "Metric", "Value"]):
        t1.rows[0].cells[i].text = h
    for row_vals in [
        ("Drift Band", diag.get("band", "N/A"), "Recommended Action", diag.get("recommended_action", "N/A")),
        ("Overlap Ratio", diag.get("overlap_ratio", "N/A"), "Total Drift (Delta)", diag.get("delta", "N/A")),
        ("SHI Score", diag.get("shi_score", "N/A"), "TTI Score", diag.get("tti_score", "N/A")),
        ("Missing in A", len(diag.get("missing_in_a", [])), "Missing in B", len(diag.get("missing_in_b", []))),
        ("Conflicting Keys", len(conflicts), "Overwrite Triggered", ugpe.get("overwrite_triggered", "N/A")),
    ]:
        cells = t1.add_row().cells
        for i, val in enumerate(row_vals):
            cells[i].text = str(val)

    doc.add_heading("2. UESP/PRCE & UGPE/LDOW Telemetry", level=1)
    t2 = doc.add_table(rows=1, cols=4)
    t2.style = "Table Grid"
    for i, h in enumerate(["Parameter", "Value", "Parameter", "Value"]):
        t2.rows[0].cells[i].text = h
    for left_k, right_k in [
        ("shi_curv", "tti_score"),
        ("psi_therm", "synthesis_a"),
        ("s_omega", "phi_newton"),
        ("phi_einstein", "kappa_q"),
        ("c_q", "g_ugpe_full"),
        ("delta_drift_tot", "alpha_eff"),
    ]:
        cells = t2.add_row().cells
        cells[0].text, cells[1].text = left_k, str(ugpe.get(left_k, "N/A"))
        cells[2].text, cells[3].text = right_k, str(ugpe.get(right_k, "N/A"))

    doc.add_heading("3. Kinematic Transition Rates", level=1)
    t3 = doc.add_table(rows=2, cols=5)
    t3.style = "Table Grid"
    headers = ["dt (seconds)", "Speed of Delta", "Speed of Change", "Restoration", "Decay"]
    values = [
        rates.get("dt_seconds", 0.0),
        rates.get("speed_of_delta", 0.0),
        rates.get("speed_of_change", 0.0),
        rates.get("speed_of_restoration", 0.0),
        rates.get("speed_of_decay", 0.0),
    ]
    for i in range(5):
        t3.rows[0].cells[i].text = headers[i]
        t3.rows[1].cells[i].text = str(values[i])

    doc.add_heading("4. Key-Level Conflicts", level=1)
    if conflicts:
        t4 = doc.add_table(rows=1, cols=3)
        t4.style = "Table Grid"
        for i, h in enumerate(["Key", "Node A", "Node B"]):
            t4.rows[0].cells[i].text = h
        for k, pair in list(conflicts.items())[:20]:
            cells = t4.add_row().cells
            cells[0].text = k
            cells[1].text = _truncate(pair.get("node_a", ""))
            cells[2].text = _truncate(pair.get("node_b", ""))
    else:
        doc.add_paragraph("No conflicting keys detected between Node A and Node B.")

    exhibits = report.get("exhibits", [])
    if exhibits:
        doc.add_heading("4b. Forensic Exhibits (Side-by-Side & Pixel Diff)", level=1)
        for ex in exhibits:
            sbs_path = Path(ex.get("side_by_side_path", ""))
            doc.add_paragraph(
                f"{ex.get('label', 'Exhibit')} — Page {int(ex.get('page_index', 0)) + 1} "
                f"| Pixel Drift: {float(ex.get('diff_pixel_ratio', 0.0)) * 100:.2f}% "
                f"| Exhibit A SHA-256: {str(ex.get('sha256', {}).get('exhibit_a', ''))[:16]}..."
            )
            if sbs_path.exists():
                doc.add_picture(str(sbs_path))

    models_used = report.get("models_used", {})
    if models_used:
        doc.add_heading("4c. Parsing & Report Orchestration Models", level=1)
        tm = doc.add_table(rows=1, cols=2)
        tm.style = "Table Grid"
        tm.rows[0].cells[0].text = "Role / Lane"
        tm.rows[0].cells[1].text = "Model / Endpoint"
        for role, model_id in models_used.items():
            cells = tm.add_row().cells
            cells[0].text = str(role)
            cells[1].text = str(model_id)

    doc.add_heading("5. PhD-Level AI Advisory (NVIDIA NIM)", level=1)
    if nim:
        raw_advisory = nim.get("advisory") or nim.get("reason") or "No advisory text returned."
        advisory = _sanitize_advisory(str(raw_advisory)) if nim.get("advisory") else str(raw_advisory)
        doc.add_paragraph(f"Status: {nim.get('status', 'unknown')} | Model: {nim.get('model', 'N/A')}")
        doc.add_paragraph(advisory)
    else:
        doc.add_paragraph("AI advisory was not requested for this run.")

    doc.save(str(out_path))


def main() -> None:
    if len(sys.argv) < 2:
        raise SystemExit("Usage: python -m src.report_builder <reconciliation_report.json>")
    json_path = Path(sys.argv[1])
    report = _load_report(json_path)
    pdf_path = json_path.with_suffix(".pdf")
    docx_path = json_path.with_suffix(".docx")
    build_pdf(report, pdf_path)
    build_docx(report, docx_path)
    print(f"Generated: {pdf_path} and {docx_path}")


if __name__ == "__main__":
    main()
