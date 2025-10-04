from __future__ import annotations

import json
import logging
import re
import unicodedata
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path

from pdfminer.high_level import extract_text
from pdfminer.layout import LAParams

from src.ingestion.fetcher import ArxivPaper

logger = logging.getLogger(__name__)


class PDFParseError(Exception):
    pass


@dataclass
class ParsedDocument:
    arxiv_id: str
    title: str
    authors: list[str]
    abstract: str
    published: datetime
    categories: list[str]
    pdf_url: str
    full_text: str
    page_count: int
    char_count: int


class PDFParser:
    def __init__(self, processed_dir: Path) -> None:
        self._processed_dir = Path(processed_dir)
        self._processed_dir.mkdir(parents=True, exist_ok=True)

    def parse(self, pdf_path: Path, metadata: ArxivPaper) -> ParsedDocument:
        try:
            # boxes_flow=None forces strict top-to-bottom, left-to-right reading order,
            # which handles multi-column arXiv PDFs far better than the default heuristic.
            laparams = LAParams(boxes_flow=None, word_margin=0.1)
            raw = extract_text(str(pdf_path), laparams=laparams)
        except Exception as exc:
            raise PDFParseError(f"Failed to extract text from {pdf_path}: {exc}") from exc

        text = clean_text(raw)
        if len(text) < 100:
            raise PDFParseError(f"Extracted text too short ({len(text)} chars) for {pdf_path}")

        # Estimate page count from form-feed characters inserted by pdfminer
        page_count = max(1, raw.count("\x0c"))

        return ParsedDocument(
            arxiv_id=metadata.arxiv_id,
            title=metadata.title,
            authors=metadata.authors,
            abstract=metadata.abstract,
            published=metadata.published,
            categories=metadata.categories,
            pdf_url=metadata.pdf_url,
            full_text=text,
            page_count=page_count,
            char_count=len(text),
        )

    def save(self, doc: ParsedDocument) -> Path:
        dest = self._processed_dir / f"{doc.arxiv_id.replace('/', '_')}.json"
        data = asdict(doc)
        data["published"] = doc.published.isoformat()
        dest.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
        logger.info("Saved parsed document: %s", dest)
        return dest

    def load(self, arxiv_id: str) -> ParsedDocument:
        path = self._processed_dir / f"{arxiv_id.replace('/', '_')}.json"
        data = json.loads(path.read_text(encoding="utf-8"))
        data["published"] = datetime.fromisoformat(data["published"])
        return ParsedDocument(**data)


def clean_text(raw: str) -> str:
    # Normalize unicode (NFC form, handles ligatures like fi, fl)
    text = unicodedata.normalize("NFC", raw)
    # Remove soft hyphen and zero-width chars
    text = text.replace("­", "").replace("​", "").replace("﻿", "")
    # Replace form-feed page breaks with double newline before other processing
    text = text.replace("\x0c", "\n\n")
    # Collapse single-char-per-line artifact from some PDF renderers:
    # lines of exactly 1 non-whitespace char get joined into words
    text = re.sub(r"(?m)^(.)$", lambda m: m.group(1), text)
    lines = text.splitlines()
    merged: list[str] = []
    buf = ""
    for line in lines:
        stripped = line.strip()
        if len(stripped) <= 2 and stripped and not stripped.isspace():
            buf += stripped
        else:
            if buf:
                merged.append(buf)
                buf = ""
            merged.append(line)
    if buf:
        merged.append(buf)
    text = "\n".join(merged)
    # Rejoin hyphenated line-breaks: "meth-\nod" → "method"
    text = re.sub(r"(\w)-\n(\w)", r"\1\2", text)
    # Collapse 3+ consecutive newlines to 2
    text = re.sub(r"\n{3,}", "\n\n", text)
    # Collapse runs of spaces/tabs (but not newlines)
    text = re.sub(r"[ \t]+", " ", text)
    return text.strip()
