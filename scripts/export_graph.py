"""CLI: export knowledge graph HTML for a paper.

Usage:
    python scripts/export_graph.py --paper 1706.03762 --output graph.html
"""
from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from configs.settings import settings
from src.generation.claude_client import ClaudeClient
from src.graph.concept_extractor import extract_triples_from_paper
from src.graph.graph_builder import KnowledgeGraph
from src.graph.graph_exporter import export_to_html
from src.ingestion.store import PGVectorStore

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


def main() -> None:
    parser = argparse.ArgumentParser(description="Export knowledge graph to HTML.")
    parser.add_argument("--paper", required=True, metavar="ARXIV_ID")
    parser.add_argument("--output", type=Path, default=None, metavar="FILE")
    args = parser.parse_args()

    store = PGVectorStore(dsn=settings.postgres_dsn)
    store.connect()
    claude = ClaudeClient(api_key=settings.anthropic_api_key)

    try:
        if not store.paper_exists(args.paper):
            logger.error("Paper not found in DB: %s", args.paper)
            sys.exit(1)

        chunks = store.get_all_chunks(arxiv_id=args.paper)
        triples = extract_triples_from_paper(args.paper, chunks, claude)
        kg = KnowledgeGraph()
        kg.add_triples(triples)

        out_path = args.output or Path(f"graph_{args.paper.replace('/', '_')}.html")
        html = export_to_html(kg, args.paper, output_path=out_path)
        logger.info("Graph exported: %s (%d nodes, %d edges)", out_path, kg.node_count(), kg.edge_count())
    finally:
        store.close()


if __name__ == "__main__":
    main()
