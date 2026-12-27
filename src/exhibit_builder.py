import hashlib
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import pypdfium2 as pdfium  # type: ignore
from PIL import Image, ImageChops, ImageDraw, ImageOps  # type: ignore


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def render_page_to_png(pdf_path: Path, page_index: int = 0, scale: float = 2.0) -> Image.Image:
    """Render an exact PDF page as a high-res PIL Image (zero AI modification)."""
    pdf = pdfium.PdfDocument(str(pdf_path))
    if page_index < 0 or page_index >= len(pdf):
        raise IndexError(f"Page {page_index} out of range for {pdf_path.name} ({len(pdf)} pages).")
    bitmap = pdf[page_index].render(scale=scale)
    return bitmap.to_pil().convert("RGB")


def crop_exhibit(
    image: Image.Image,
    bbox: Optional[Tuple[int, int, int, int]] = None,
) -> Image.Image:
    """Optionally crop (left, top, right, bottom) to isolate a specific exhibit/signature/table."""
    if bbox is None:
        return image.copy()
    w, h = image.size
    left, top, right, bottom = bbox
    return image.crop((max(0, left), max(0, top), min(w, right), min(h, bottom)))


def build_forensic_exhibit_pair(
    pdf_a: Path,
    pdf_b: Path,
    out_dir: Path,
    page_index: int = 0,
    bbox: Optional[Tuple[int, int, int, int]] = None,
    label: str = "exhibit_1",
) -> Dict[str, Any]:
    """
    Create pixel-exact Exhibit A, Exhibit B, and a highlighted forensic diff overlay.
    Returns paths, SHA-256 hashes, and exact pixel-change ratio for chain-of-custody.
    """
    out_dir.mkdir(parents=True, exist_ok=True)

    img_a = crop_exhibit(render_page_to_png(pdf_a, page_index=page_index), bbox)
    img_b = crop_exhibit(render_page_to_png(pdf_b, page_index=page_index), bbox)

    # Align canvas sizes without stretching Exhibit A or B content
    target_w = max(img_a.width, img_b.width)
    target_h = max(img_a.height, img_b.height)
    canvas_a = Image.new("RGB", (target_w, target_h), (255, 255, 255))
    canvas_b = Image.new("RGB", (target_w, target_h), (255, 255, 255))
    canvas_a.paste(img_a, (0, 0))
    canvas_b.paste(img_b, (0, 0))

    # Exact pixel diff mask (catches subtle plagiarism edits, altered digits, shifted text)
    diff = ImageChops.difference(canvas_a, canvas_b)
    gray_diff = ImageOps.grayscale(diff)
    mask = gray_diff.point(lambda p: 255 if p > 18 else 0)

    changed_pixels = sum(1 for px in mask.getdata() if px > 0)
    total_pixels = max(1, target_w * target_h)
    diff_ratio = round(changed_pixels / total_pixels, 6)

    # Highlight changes in bright magenta on top of a dimmed Exhibit B backdrop
    overlay = canvas_b.copy()
    highlight = Image.new("RGB", (target_w, target_h), (255, 0, 128))
    overlay.paste(highlight, (0, 0), mask)

    path_a = out_dir / f"{label}_A.png"
    path_b = out_dir / f"{label}_B.png"
    path_diff = out_dir / f"{label}_DIFF.png"
    path_side_by_side = out_dir / f"{label}_SIDE_BY_SIDE.png"

    canvas_a.save(path_a, format="PNG")
    canvas_b.save(path_b, format="PNG")
    overlay.save(path_diff, format="PNG")

    # Side-by-side strip (Exhibit A | Exhibit B | Diff Overlay) for ReportLab PDF / DOCX
    pad = 16
    strip = Image.new("RGB", (target_w * 3 + pad * 2, target_h + 36), (247, 243, 252))
    draw = ImageDraw.Draw(strip)
    draw.text((10, 10), f"EXHIBIT A ({pdf_a.name} p.{page_index + 1})", fill=(22, 18, 36))
    draw.text((target_w + pad + 10, 10), f"EXHIBIT B ({pdf_b.name} p.{page_index + 1})", fill=(22, 18, 36))
    draw.text((target_w * 2 + pad * 2 + 10, 10), f"FORENSIC DIFF ({diff_ratio * 100:.2f}% changed)", fill=(120, 81, 169))
    strip.paste(canvas_a, (0, 36))
    strip.paste(canvas_b, (target_w + pad, 36))
    strip.paste(overlay, (target_w * 2 + pad * 2, 36))
    strip.save(path_side_by_side, format="PNG")

    return {
        "label": label,
        "page_index": page_index,
        "diff_pixel_ratio": diff_ratio,
        "exhibit_a_path": str(path_a),
        "exhibit_b_path": str(path_b),
        "diff_overlay_path": str(path_diff),
        "side_by_side_path": str(path_side_by_side),
        "sha256": {
            "exhibit_a": _sha256_file(path_a),
            "exhibit_b": _sha256_file(path_b),
            "diff_overlay": _sha256_file(path_diff),
        },
    }
