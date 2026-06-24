"""Unit tests for document_parser.py."""

from __future__ import annotations

import io

import pytest
from docx import Document
from pptx import Presentation
from pptx.util import Inches

from document_parser import (
    DocumentParseError,
    clean_extracted_text,
    extract_text_from_bytes,
    validate_upload,
)


def _make_docx(paragraphs: list[str]) -> bytes:
    doc = Document()
    for para in paragraphs:
        doc.add_paragraph(para)
    buf = io.BytesIO()
    doc.save(buf)
    return buf.getvalue()


def _make_pptx(slides: list[list[str]]) -> bytes:
    prs = Presentation()
    blank_layout = prs.slide_layouts[6]
    for slide_texts in slides:
        slide = prs.slides.add_slide(blank_layout)
        for idx, text in enumerate(slide_texts):
            box = slide.shapes.add_textbox(
                left=Inches(1),
                top=Inches(1 + idx * 1.2),
                width=Inches(8),
                height=Inches(1),
            )
            box.text_frame.text = text
    buf = io.BytesIO()
    prs.save(buf)
    return buf.getvalue()


def test_clean_extracted_text_strips_control_characters():
    raw = "Hello\x00world\n\n\n\nNext"
    assert clean_extracted_text(raw) == "Helloworld\n\nNext"


def test_validate_upload_rejects_unsupported_extension():
    with pytest.raises(DocumentParseError, match="Unsupported file type"):
        validate_upload("deck.txt", b"hello world " * 20)


def test_validate_upload_rejects_empty_file():
    with pytest.raises(DocumentParseError, match="empty"):
        validate_upload("deck.pdf", b"")


def test_validate_upload_rejects_invalid_pdf_signature():
    with pytest.raises(DocumentParseError, match="valid PDF"):
        validate_upload("deck.pdf", b"NOT_A_PDF" + b"x" * 200)


def test_extract_docx_returns_paragraph_text():
    content = _make_docx(
        [
            "NovaPay — Frictionless Payments",
            "Problem: 1.4B adults remain unbanked across emerging markets.",
            "Solution: Mobile-first merchant payments with biometric KYC.",
        ]
    )
    text = extract_text_from_bytes("deck.docx", content)
    assert "NovaPay" in text
    assert "unbanked" in text
    assert len(text) >= 100


def test_extract_pptx_returns_slides_in_order():
    content = _make_pptx(
        [
            ["Slide 1 Title", "Opening hook for investors"],
            ["Market Size", "TAM $48B in Sub-Saharan Africa"],
        ]
    )
    text = extract_text_from_bytes("deck.pptx", content)
    assert "## Slide 1" in text
    assert "## Slide 2" in text
    assert text.index("Slide 1 Title") < text.index("Market Size")
    assert len(text) >= 100


def test_extract_text_rejects_insufficient_content():
    content = _make_docx(["Too short"])
    with pytest.raises(DocumentParseError, match="enough text"):
        extract_text_from_bytes("deck.docx", content)
