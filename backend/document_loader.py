"""
Document Loader — Extracts text from PDF, TXT, and DOCX files.

Supports:
  - PDF: via PyPDF2 (page-aware extraction)
  - TXT: direct reading
  - DOCX: via python-docx (paragraph-aware extraction)
"""

import os
from typing import Optional
from dataclasses import dataclass


@dataclass
class DocumentPage:
    """A single page/section of extracted text."""
    text: str
    page_number: int
    filename: str


def load_document(filepath: str) -> list[DocumentPage]:
    """Load a document and return a list of pages with text.

    Automatically detects file type from extension.
    Returns one DocumentPage per page (PDF) or per logical section (TXT/DOCX).
    """
    ext = os.path.splitext(filepath)[1].lower()
    filename = os.path.basename(filepath)

    if ext == ".pdf":
        return _load_pdf(filepath, filename)
    elif ext == ".txt":
        return _load_txt(filepath, filename)
    elif ext == ".docx":
        return _load_docx(filepath, filename)
    elif ext == ".md":
        return _load_txt(filepath, filename)  # Markdown is just text
    else:
        raise ValueError(f"Unsupported file type: {ext}")


def _load_pdf(filepath: str, filename: str) -> list[DocumentPage]:
    """Extract text from PDF, one DocumentPage per page."""
    from PyPDF2 import PdfReader

    reader = PdfReader(filepath)
    pages = []
    for i, page in enumerate(reader.pages):
        text = page.extract_text()
        if text and text.strip():
            pages.append(DocumentPage(
                text=text.strip(),
                page_number=i + 1,
                filename=filename,
            ))
    return pages


def _load_txt(filepath: str, filename: str) -> list[DocumentPage]:
    """Load a text file as a single page."""
    with open(filepath, "r", encoding="utf-8", errors="ignore") as f:
        text = f.read()

    if not text.strip():
        return []

    # Split large text files into ~3000 char pages for manageability
    pages = []
    chunk_size = 3000
    lines = text.split("\n")
    current_chunk = []
    current_len = 0
    page_num = 1

    for line in lines:
        current_chunk.append(line)
        current_len += len(line) + 1
        if current_len >= chunk_size:
            pages.append(DocumentPage(
                text="\n".join(current_chunk).strip(),
                page_number=page_num,
                filename=filename,
            ))
            current_chunk = []
            current_len = 0
            page_num += 1

    if current_chunk:
        pages.append(DocumentPage(
            text="\n".join(current_chunk).strip(),
            page_number=page_num,
            filename=filename,
        ))

    return pages


def _load_docx(filepath: str, filename: str) -> list[DocumentPage]:
    """Extract text from DOCX, grouping paragraphs into logical pages."""
    from docx import Document

    doc = Document(filepath)
    paragraphs = [p.text for p in doc.paragraphs if p.text.strip()]

    if not paragraphs:
        return []

    # Group ~10 paragraphs per "page"
    pages = []
    group_size = 10
    for i in range(0, len(paragraphs), group_size):
        group = paragraphs[i:i + group_size]
        pages.append(DocumentPage(
            text="\n\n".join(group),
            page_number=(i // group_size) + 1,
            filename=filename,
        ))

    return pages


def get_supported_extensions() -> list[str]:
    """Return list of supported file extensions."""
    return [".pdf", ".txt", ".docx", ".md"]
