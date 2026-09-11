"""Document loader utilities for local PDF, DOCX, TXT, and Markdown files.

Provides dedicated loader functions that parse documents and return text segments
annotated with location metadata (page numbers or section headings).
"""

import os
from typing import Any, Dict, List
import pymupdf  # PyMuPDF
import docx


def load_pdf(path: str) -> List[Dict[str, Any]]:
    """Extract text page-by-page from a PDF file using PyMuPDF.

    Args:
        path (str): File path to the PDF document.

    Returns:
        List[Dict[str, Any]]: List of dictionary segments containing 'text' and 'page_number'.

    Raises:
        FileNotFoundError: If specified PDF file path does not exist.
        ValueError: If PDF file is corrupted or contains no extractable text.
    """
    if not os.path.exists(path):
        raise FileNotFoundError(f"PDF file not found at path: {path}")

    segments: List[Dict[str, Any]] = []
    try:
        doc = pymupdf.open(path)
        for page_index in range(len(doc)):
            page = doc[page_index]
            page_text = page.get_text("text").strip()
            if page_text:
                segments.append({
                    "text": page_text,
                    "page_number": page_index + 1
                })
        doc.close()
    except Exception as exc:
        raise ValueError(f"Failed to load PDF file '{path}': {str(exc)}") from exc

    if not segments:
        raise ValueError(f"No extractable text found in PDF document: {path}")

    return segments


def load_docx(path: str) -> List[Dict[str, Any]]:
    """Extract text section-by-section or paragraph-by-paragraph from a DOCX file.

    Args:
        path (str): File path to the Microsoft Word document.

    Returns:
        List[Dict[str, Any]]: List of dictionary segments containing 'text' and 'section'.

    Raises:
        FileNotFoundError: If specified DOCX file path does not exist.
        ValueError: If DOCX file cannot be read or contains no extractable text.
    """
    if not os.path.exists(path):
        raise FileNotFoundError(f"DOCX file not found at path: {path}")

    segments: List[Dict[str, Any]] = []
    try:
        document = docx.Document(path)
        current_section = "Document Body"
        accumulated_text: List[str] = []

        for paragraph in document.paragraphs:
            text = paragraph.text.strip()
            if not text:
                continue

            # Check if paragraph is a heading to create logical section boundaries
            if paragraph.style.name.startswith("Heading"):
                if accumulated_text:
                    segments.append({
                        "text": "\n".join(accumulated_text),
                        "section": current_section
                    })
                    accumulated_text = []
                current_section = text
            else:
                accumulated_text.append(text)

        if accumulated_text:
            segments.append({
                "text": "\n".join(accumulated_text),
                "section": current_section
            })
    except Exception as exc:
        raise ValueError(f"Failed to load DOCX file '{path}': {str(exc)}") from exc

    if not segments:
        raise ValueError(f"No extractable text found in DOCX document: {path}")

    return segments


def load_text_or_markdown(path: str) -> List[Dict[str, Any]]:
    """Extract text from plain text or Markdown files.

    Args:
        path (str): File path to TXT or MD document.

    Returns:
        List[Dict[str, Any]]: List containing single segment with key 'text'.

    Raises:
        FileNotFoundError: If specified text file path does not exist.
        ValueError: If text file cannot be decoded or is empty.
    """
    if not os.path.exists(path):
        raise FileNotFoundError(f"Text file not found at path: {path}")

    try:
        with open(path, "r", encoding="utf-8") as file:
            content = file.read().strip()
    except UnicodeDecodeError:
        # Fallback encoding attempt
        with open(path, "r", encoding="latin-1") as file:
            content = file.read().strip()
    except Exception as exc:
        raise ValueError(f"Failed to read file '{path}': {str(exc)}") from exc

    if not content:
        raise ValueError(f"File is empty: {path}")

    return [{"text": content}]
