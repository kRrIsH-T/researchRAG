from __future__ import annotations

import logging
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import arxiv
from tenacity import retry, stop_after_attempt, wait_exponential

logger = logging.getLogger(__name__)


class ArxivFetchError(Exception):
    pass


class PDFDownloadError(Exception):
    pass


@dataclass
class ArxivPaper:
    arxiv_id: str
    title: str
    authors: list[str]
    abstract: str
    pdf_url: str
    published: datetime
    categories: list[str]


class ArxivFetcher:
    def __init__(self, download_dir: Path, max_results: int = 1) -> None:
        self._download_dir = Path(download_dir)
        self._download_dir.mkdir(parents=True, exist_ok=True)
        self._max_results = max_results
        self._client = arxiv.Client(page_size=max_results, delay_seconds=3.0)

    @retry(stop=stop_after_attempt(3), wait=wait_exponential(min=2, max=10))
    def fetch_metadata(self, arxiv_id: str) -> ArxivPaper:
        search = arxiv.Search(id_list=[arxiv_id])
        results = list(self._client.results(search))
        if not results:
            raise ArxivFetchError(f"No paper found for ID: {arxiv_id}")
        r = results[0]
        return ArxivPaper(
            arxiv_id=arxiv_id,
            title=r.title,
            authors=[a.name for a in r.authors],
            abstract=r.summary,
            pdf_url=r.pdf_url,
            published=r.published,
            categories=r.categories,
        )

    @retry(stop=stop_after_attempt(3), wait=wait_exponential(min=2, max=10))
    def download_pdf(self, paper: ArxivPaper) -> Path:
        dest = self._download_dir / f"{paper.arxiv_id.replace('/', '_')}.pdf"
        if dest.exists():
            logger.debug("PDF already exists, skipping download: %s", dest)
            return dest
        result = arxiv.Search(id_list=[paper.arxiv_id])
        items = list(self._client.results(result))
        if not items:
            raise PDFDownloadError(f"Could not re-fetch paper to download PDF: {paper.arxiv_id}")
        items[0].download_pdf(dirpath=str(self._download_dir), filename=dest.name)
        logger.info("Downloaded PDF: %s", dest)
        return dest

    def fetch_batch(self, arxiv_ids: list[str]) -> list[ArxivPaper]:
        search = arxiv.Search(id_list=arxiv_ids)
        results = list(self._client.results(search))
        found_ids = {r.entry_id.split("/")[-1].split("v")[0] for r in results}
        for aid in arxiv_ids:
            if aid not in found_ids:
                logger.warning("Paper not found in batch: %s", aid)
        papers = []
        for r in results:
            aid = r.entry_id.split("/")[-1].split("v")[0]
            papers.append(
                ArxivPaper(
                    arxiv_id=aid,
                    title=r.title,
                    authors=[a.name for a in r.authors],
                    abstract=r.summary,
                    pdf_url=r.pdf_url,
                    published=r.published,
                    categories=r.categories,
                )
            )
        return papers
