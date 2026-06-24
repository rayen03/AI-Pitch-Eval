"""PitchLens — Extract plain text from uploaded pitch deck files (PDF, DOCX, PPTX)."""

from __future__ import annotations

import io
import re
import zipfile
from pathlib import Path

from docx import Document
from pptx import Presentation
from pptx.enum.shapes import MSO_SHAPE_TYPE
from pypdf import PdfReader

ALLOWED_EXTENSIONS = frozenset({".pdf", ".docx", ".pptx"})
MAX_FILE_SIZE_BYTES = 25 * 1024 * 1024  # 25 MB
MIN_EXTRACTED_CHARS = 100


class DocumentParseError(ValueError):
    """Raised when a file cannot be parsed or yields insufficient text."""


def validate_upload(filename: str, content: bytes) -> str:
    """Validate filename extension, size, and basic file signature.

    Returns:
        Normalised lowercase extension (e.g. ``.pdf``).

    Raises:
        DocumentParseError: on invalid type, size, or corrupt container.
    """
    if not filename or not filename.strip():
        raise DocumentParseError("Filename is required.")

    ext = Path(filename).suffix.lower()
    if ext not in ALLOWED_EXTENSIONS:
        allowed = ", ".join(sorted(ALLOWED_EXTENSIONS))
        raise DocumentParseError(f"Unsupported file type '{ext or '(none)'}'. Allowed: {allowed}")

    if not content:
        raise DocumentParseError("Uploaded file is empty.")

    if len(content) > MAX_FILE_SIZE_BYTES:
        raise DocumentParseError(
            f"File exceeds the {MAX_FILE_SIZE_BYTES // (1024 * 1024)} MB size limit."
        )

    _validate_signature(ext, content)
    return ext


def _validate_signature(ext: str, content: bytes) -> None:
    if ext == ".pdf":
        if not content.startswith(b"%PDF"):
            raise DocumentParseError("File does not appear to be a valid PDF.")
        return

    # DOCX and PPTX are ZIP-based Office Open XML packages
    if not content.startswith(b"PK"):
        raise DocumentParseError(f"File does not appear to be a valid {ext} document.")

    try:
        with zipfile.ZipFile(io.BytesIO(content)) as zf:
            names = set(zf.namelist())
    except zipfile.BadZipFile as exc:
        raise DocumentParseError(f"Corrupt {ext} archive.") from exc

    if ext == ".docx" and "[Content_Types].xml" not in names:
        raise DocumentParseError("File does not appear to be a valid Word document.")
    if ext == ".pptx" and "ppt/presentation.xml" not in names:
        raise DocumentParseError("File does not appear to be a valid PowerPoint presentation.")


def clean_extracted_text(text: str) -> str:
    """Strip control characters and normalise whitespace before LLM evaluation."""
    text = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]", "", text)
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def extract_text_from_bytes(filename: str, content: bytes) -> str:
    """Parse an uploaded file and return cleansed plain text.

    Raises:
        DocumentParseError: on validation or extraction failure.
    """
    ext = validate_upload(filename, content)

    if ext == ".pdf":
        raw = _extract_pdf(content)
    elif ext == ".docx":
        raw = _extract_docx(content)
    else:
        raw = _extract_pptx(content)

    cleaned = clean_extracted_text(raw)
    if len(cleaned) < MIN_EXTRACTED_CHARS:
        raise DocumentParseError(
            f"Could not extract enough text from the file "
            f"(minimum {MIN_EXTRACTED_CHARS} characters required)."
        )
    return cleaned


def _extract_pdf(content: bytes) -> str:
    try:
        reader = PdfReader(io.BytesIO(content))
    except Exception as exc:
        raise DocumentParseError("Failed to read PDF.") from exc

    parts: list[str] = []
    for page_num, page in enumerate(reader.pages, start=1):
        try:
            page_text = page.extract_text() or ""
        except Exception:
            page_text = ""
        page_text = page_text.strip()
        if page_text:
            parts.append(f"## Page {page_num}\n{page_text}")

    if not parts:
        raise DocumentParseError("No readable text found in PDF.")
    return "\n\n".join(parts)


def _extract_docx(content: bytes) -> str:
    try:
        doc = Document(io.BytesIO(content))
    except Exception as exc:
        raise DocumentParseError("Failed to read Word document.") from exc

    parts: list[str] = []

    for para in doc.paragraphs:
        text = para.text.strip()
        if text:
            parts.append(text)

    for table in doc.tables:
        for row in table.rows:
            row_cells = [cell.text.strip() for cell in row.cells if cell.text.strip()]
            if row_cells:
                parts.append(" | ".join(row_cells))

    if not parts:
        raise DocumentParseError("No readable text found in Word document.")
    return "\n".join(parts)


def _shape_text(shape) -> list[str]:
    """Recursively collect text from a shape (including grouped shapes)."""
    texts: list[str] = []

    if shape.shape_type == MSO_SHAPE_TYPE.GROUP:
        for child in shape.shapes:
            texts.extend(_shape_text(child))
        return texts

    if shape.has_text_frame:
        frame_text = shape.text_frame.text.strip()
        if frame_text:
            texts.append(frame_text)
    elif shape.has_table:
        for row in shape.table.rows:
            row_cells = [cell.text.strip() for cell in row.cells if cell.text.strip()]
            if row_cells:
                texts.append(" | ".join(row_cells))

    return texts


def _extract_pptx(content: bytes) -> str:
    try:
        prs = Presentation(io.BytesIO(content))
    except Exception as exc:
        raise DocumentParseError("Failed to read PowerPoint presentation.") from exc

    parts: list[str] = []
    for slide_num, slide in enumerate(prs.slides, start=1):
        slide_parts: list[str] = []
        for shape in slide.shapes:
            slide_parts.extend(_shape_text(shape))

        # Preserve reading order while deduplicating identical adjacent blocks
        deduped: list[str] = []
        for block in slide_parts:
            if not deduped or deduped[-1] != block:
                deduped.append(block)

        if deduped:
            parts.append(f"## Slide {slide_num}\n" + "\n".join(deduped))

    if not parts:
        raise DocumentParseError("No readable text found in PowerPoint presentation.")
    return "\n\n".join(parts)
