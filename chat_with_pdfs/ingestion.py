"""Document loading and token-aware, page-preserving chunking."""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from io import BytesIO
from pathlib import Path

SUPPORTED_EXTENSIONS = {".pdf", ".md", ".txt", ".docx"}


@dataclass(frozen=True)
class TextUnit:
    source: str
    page: int | None
    text: str


@dataclass(frozen=True)
class Chunk:
    id: str
    source: str
    page: int | None
    index: int
    text: str


def clean_text(text: str) -> str:
    text = text.replace("\x00", " ")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def load_file(path: Path, source: str | None = None) -> list[TextUnit]:
    """Load a supported local file while retaining PDF page boundaries."""
    label = source or path.name
    suffix = path.suffix.lower()
    if suffix not in SUPPORTED_EXTENSIONS:
        raise ValueError(f"Unsupported file type: {suffix}")
    if suffix == ".pdf":
        from pypdf import PdfReader

        reader = PdfReader(path)
        units = [
            TextUnit(label, page_number, clean_text(page.extract_text() or ""))
            for page_number, page in enumerate(reader.pages, start=1)
        ]
    elif suffix == ".docx":
        from docx import Document

        document = Document(path)
        units = [TextUnit(label, None, clean_text("\n".join(p.text for p in document.paragraphs)))]
    else:
        units = [TextUnit(label, None, clean_text(path.read_text(encoding="utf-8")))]
    return [unit for unit in units if unit.text]


def chunk_units(
    units: list[TextUnit], tokenizer: object, chunk_size: int = 450, overlap: int = 80
) -> list[Chunk]:
    """Create overlapping token windows without crossing PDF page boundaries."""
    if chunk_size <= 0 or overlap < 0 or overlap >= chunk_size:
        raise ValueError("Require chunk_size > 0 and 0 <= overlap < chunk_size")
    chunks: list[Chunk] = []
    index = 0
    for unit in units:
        token_ids = tokenizer.encode(unit.text, add_special_tokens=False)
        step = chunk_size - overlap
        for start in range(0, len(token_ids), step):
            window = token_ids[start : start + chunk_size]
            if not window:
                break
            text = tokenizer.decode(window, skip_special_tokens=True).strip()
            identity = f"{unit.source}|{unit.page}|{index}|{text}".encode("utf-8")
            chunks.append(
                Chunk(
                    id=hashlib.sha256(identity).hexdigest(),
                    source=unit.source,
                    page=unit.page,
                    index=index,
                    text=text,
                )
            )
            index += 1
            if start + chunk_size >= len(token_ids):
                break
    return chunks


def content_hash(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()

