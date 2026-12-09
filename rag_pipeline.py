"""Document extraction, OCR, chunking, embeddings and FAISS retrieval."""
from __future__ import annotations

import re
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import cv2
import faiss
import numpy as np
import pymupdf
import pytesseract
from PIL import Image
from sentence_transformers import SentenceTransformer

EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
MAX_PDF_BYTES = 15 * 1024 * 1024
MAX_PAGES = 35
MAX_WORDS = 50_000
CHUNK_SIZE = 200
CHUNK_OVERLAP = 50


@dataclass
class DocumentIndex:
    """Per-session document data; Gradio stores a separate copy per session."""
    filename: str
    chunks: list[str]
    pages: list[int]
    embeddings: np.ndarray


@lru_cache(maxsize=1)
def get_encoder() -> SentenceTransformer:
    return SentenceTransformer(EMBEDDING_MODEL)


def clean_text(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def chunk_text(text: str, chunk_size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP) -> list[str]:
    if chunk_size <= 0 or not 0 <= overlap < chunk_size:
        raise ValueError("Overlap must be nonnegative and smaller than chunk size.")
    words = clean_text(text).split()
    chunks = []
    for start in range(0, len(words), chunk_size - overlap):
        chunks.append(" ".join(words[start:start + chunk_size]))
        if start + chunk_size >= len(words):
            break
    return chunks


def _ocr_page(page: pymupdf.Page) -> str:
    """Fallback for scanned pages, based on the Colab OpenCV + Tesseract pipeline."""
    pix = page.get_pixmap(dpi=200, alpha=False)
    image = Image.frombytes("RGB", (pix.width, pix.height), pix.samples)
    image_array = np.asarray(image)
    gray = cv2.cvtColor(image_array, cv2.COLOR_RGB2GRAY)
    _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    denoised = cv2.medianBlur(binary, 3)
    return pytesseract.image_to_string(denoised)


def ingest_pdf(path: str) -> DocumentIndex:
    """Convert PDF to overlapping page-labelled chunks and embedded vectors."""
    file_path = Path(path)
    if file_path.suffix.lower() != ".pdf":
        raise ValueError("Please upload a PDF file.")
    if not file_path.is_file() or file_path.stat().st_size == 0:
        raise ValueError("The uploaded file is empty or unavailable.")
    if file_path.stat().st_size > MAX_PDF_BYTES:
        raise ValueError("This PDF is over the 15 MB limit. Please upload a smaller file.")

    chunks: list[str] = []
    pages: list[int] = []
    words_processed = 0
    try:
        with pymupdf.open(str(file_path)) as document:
            if document.needs_pass:
                raise ValueError("Password-protected PDFs are not supported.")
            if len(document) == 0:
                raise ValueError("The PDF has no pages.")
            if len(document) > MAX_PAGES:
                raise ValueError(f"Please upload a PDF with at most {MAX_PAGES} pages.")
            for page_number, page in enumerate(document, start=1):
                text = page.get_text("text")
                if len(text.strip()) < 30:
                    try:
                        text = _ocr_page(page)
                    except pytesseract.TesseractNotFoundError as exc:
                        raise RuntimeError("Tesseract is required for scanned PDFs. See packages.txt.") from exc
                text = clean_text(text)
                if not text:
                    continue
                words_processed += len(text.split())
                if words_processed > MAX_WORDS:
                    raise ValueError("The PDF exceeds the 50,000-word demo limit.")
                for chunk in chunk_text(text):
                    chunks.append(chunk)
                    pages.append(page_number)
    except (pymupdf.FileDataError, pymupdf.EmptyFileError) as exc:
        raise ValueError("This file could not be opened as a valid PDF.") from exc

    if not chunks:
        raise ValueError("No readable text was detected. Try a clearer PDF scan.")
    embeddings = np.asarray(get_encoder().encode(chunks), dtype="float32")
    if embeddings.ndim != 2 or embeddings.shape[0] != len(chunks):
        raise RuntimeError("Embedding generation returned an unexpected result.")
    return DocumentIndex(file_path.name, chunks, pages, embeddings)


def retrieve_context(question: str, document: DocumentIndex, k: int = 3) -> tuple[str, list[int]]:
    """Find nearest passages using FAISS's squared L2 distance."""
    if not question.strip():
        raise ValueError("Please enter a question.")
    if k < 1:
        raise ValueError("k must be at least 1.")
    vectors = np.ascontiguousarray(document.embeddings, dtype="float32")
    index = faiss.IndexFlatL2(vectors.shape[1])
    index.add(vectors)
    question_vector = np.asarray(get_encoder().encode([question]), dtype="float32")
    _distances, indices = index.search(question_vector, min(k, index.ntotal))
    passages = []
    source_pages = []
    for i in indices[0]:
        position = int(i)
        page = document.pages[position]
        passages.append(f"[Page {page}]\n{document.chunks[position]}")
        if page not in source_pages:
            source_pages.append(page)
    return "\n\n---\n\n".join(passages), source_pages
