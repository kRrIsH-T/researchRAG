"""ResearchPal Gradio UI.

Tabs:
  1. Search & Ingest  — search ArXiv, preview abstract, ingest selected papers
  2. Query            — ask questions across ingested papers, see citations
  3. Knowledge Graph  — visualise the concept graph for any ingested paper
  4. Library          — list all ingested papers
"""
from __future__ import annotations

import sys
from pathlib import Path

import gradio as gr

sys.path.insert(0, str(Path(__file__).parent))

from configs.settings import settings
from src.generation.llm_client import get_llm_client
from src.ingestion.chunker import RecursiveChunker
from src.ingestion.embedder import BGEEmbedder
from src.ingestion.fetcher import ArxivFetcher
from src.ingestion.parser import PDFParser
from src.ingestion.store import PGVectorStore
from src.retrieval.bm25_index import BM25Index

# ── Shared singletons ────────────────────────────────────────────────────────

_store = PGVectorStore(dsn=settings.postgres_dsn)
_store.connect()

_embedder = BGEEmbedder(device=settings.embedder_device, batch_size=settings.embedder_batch_size)

_bm25 = BM25Index()
_chunks = _store.get_all_chunks()
if _chunks:
    _bm25.build(_chunks)

_llm = get_llm_client(max_tokens=settings.claude_max_tokens)
_fetcher = ArxivFetcher(download_dir=settings.data_raw_dir)
_parser = PDFParser(processed_dir=settings.data_processed_dir)
_chunker = RecursiveChunker()

# ── State helpers ────────────────────────────────────────────────────────────

_search_results: list = []   # last ArXiv search hits

# Single shared ArXiv client — it tracks the time of the last request so the
# 3s politeness delay is honoured across the whole session, not reset per call.
import arxiv as _arxiv
from tenacity import retry, retry_if_exception_type, stop_after_attempt, wait_exponential

_arxiv_client = _arxiv.Client(page_size=20, delay_seconds=3.0, num_retries=3)


@retry(
    retry=retry_if_exception_type(_arxiv.HTTPError),
    wait=wait_exponential(multiplier=2, min=4, max=30),
    stop=stop_after_attempt(3),
    reraise=True,
)
def _arxiv_search(query: str, max_results: int) -> list:
    """Run an ArXiv search with exponential backoff on HTTP errors (429/503)."""
    search = _arxiv.Search(query=query, max_results=max_results)
    return list(_arxiv_client.results(search))


def _paper_list() -> list[str]:
    """IDs of all papers currently in the DB."""
    rows = _store.get_all_chunks()
    ids = sorted({r["arxiv_id"] for r in rows})
    return ids


# ── Tab 1: Search & Ingest ───────────────────────────────────────────────────

def search_arxiv(query: str, max_results: int):
    """Search ArXiv — returns (CheckboxGroup, preview Dropdown, status)."""
    global _search_results
    if not query.strip():
        return (
            gr.CheckboxGroup(choices=[], value=[]),
            gr.Dropdown(choices=[], value=None),
            "Enter a search query.",
        )
    try:
        results = _arxiv_search(query, int(max_results))
    except Exception as exc:
        msg = str(exc)
        if "429" in msg:
            msg = "ArXiv is rate-limiting (HTTP 429). Wait ~30 seconds and try again."
        else:
            msg = f"ArXiv search failed: {msg}. Try again in a few seconds."
        return (
            gr.CheckboxGroup(choices=[], value=[]),
            gr.Dropdown(choices=[], value=None),
            msg,
        )
    _search_results = results
    choices = [
        f"{r.entry_id.split('/')[-1].split('v')[0]} — {r.title[:80]}"
        for r in results
    ]
    if not choices:
        return (
            gr.CheckboxGroup(choices=[], value=[]),
            gr.Dropdown(choices=[], value=None),
            "No results found.",
        )
    return (
        gr.CheckboxGroup(choices=choices, value=[]),
        gr.Dropdown(choices=choices, value=choices[0]),
        f"Found {len(choices)} papers. Check boxes to select for ingestion, or pick one below to preview.",
    )


def _parse_selection(selection) -> str:
    """Normalise dropdown value — Gradio 6 may pass a list or a string."""
    if isinstance(selection, list):
        selection = selection[0] if selection else ""
    return (selection or "").split(" — ")[0].strip()


def show_abstract(selection) -> str:
    """Show abstract for the selected search result."""
    global _search_results
    if not selection or not _search_results:
        return ""
    arxiv_id = _parse_selection(selection)
    for r in _search_results:
        rid = r.entry_id.split("/")[-1].split("v")[0]
        if rid == arxiv_id:
            authors = ", ".join(a.name for a in r.authors[:3])
            if len(r.authors) > 3:
                authors += " et al."
            return (
                f"**{r.title}**\n\n"
                f"*{authors} ({r.published.year})*\n\n"
                f"**Categories:** {', '.join(r.categories)}\n\n"
                f"**Abstract:**\n\n{r.summary}"
            )
    return ""


def ingest_papers(selections) -> str:
    """Download, parse, chunk, embed and store the selected papers."""
    if not selections:
        return "Select at least one paper first."
    if isinstance(selections, str):
        selections = [selections]

    messages = []
    for selection in selections:
        arxiv_id = _parse_selection(selection)
        if not arxiv_id:
            continue
        if _store.paper_exists(arxiv_id):
            messages.append(f"✓ `{arxiv_id}` is already in your library.")
            continue

        try:
            paper = _fetcher.fetch_metadata(arxiv_id)
            pdf_path = _fetcher.download_pdf(paper)
            doc = _parser.parse(pdf_path, paper)
            _parser.save(doc)
            chunks = _chunker.chunk(doc)
            chunk_vectors = _embedder.embed_chunks(chunks)
            _store.upsert_paper(paper)
            _store.upsert_chunks(chunks)
            _store.upsert_embeddings(chunk_vectors)
            _bm25.add_chunks([
                {"chunk_id": c.chunk_id, "text": c.text,
                 "arxiv_id": c.arxiv_id, "chunk_index": c.chunk_index}
                for c in chunks
            ])
            messages.append(f"✓ Ingested **{paper.title}** ({len(chunks)} chunks)")
        except Exception as exc:
            messages.append(f"✗ Failed to ingest `{arxiv_id}`: {exc}")

    return "\n".join(messages) if messages else "No valid papers selected."


# ── Tab 2: Query ─────────────────────────────────────────────────────────────

def run_query(query: str, paper_ids: list[str], history: list) -> tuple[list, str]:
    """Run hybrid RAG query and return updated chat history."""
    if not query.strip():
        return history, ""

    from src.generation.citation_extractor import extract_cited_chunk_ids, resolve_citations
    from src.generation.context_assembler import assemble_context
    from src.generation.formatter import format_response
    from src.generation.prompt_builder import SYSTEM_PROMPT, build_messages
    from src.retrieval.confidence import gate_by_confidence, normalise_scores
    from src.retrieval.dense_search import DenseSearcher
    from src.retrieval.dynamic_k import select_k
    from src.retrieval.fusion import merge_results

    paper_ids = paper_ids or None
    k = select_k(query, k_min=settings.k_min, k_max=settings.k_max, base_k=settings.k_base)

    # Scale retrieval breadth by the number of selected papers so each paper
    # gets fair representation in the fused result set (otherwise one paper's
    # chunks dominate and the context assembler truncates the rest).
    n_papers = len(paper_ids) if paper_ids else 1
    retrieval_k = k * max(n_papers, 1)

    dense = DenseSearcher(_store, _embedder)
    bm25_results = _bm25.search(query, k=retrieval_k, arxiv_ids=paper_ids)
    if bm25_results:
        enriched = {c["chunk_id"]: c for c in _store.get_chunks_by_ids([r["chunk_id"] for r in bm25_results])}
        for r in bm25_results:
            r.update(enriched.get(r["chunk_id"], {}))
    dense_results = dense.search(query, k=retrieval_k, arxiv_ids=paper_ids)
    fused = merge_results(bm25_results, dense_results, k_constant=settings.rrf_k_constant)
    normalise_scores(fused)
    gated = gate_by_confidence(fused, threshold=settings.confidence_threshold)
    # Give the context budget room to hold chunks from several papers at once.
    max_tokens = 6000 * max(n_papers, 1)
    final_chunks, context_str = assemble_context(gated, max_tokens=max_tokens)

    arxiv_ids = list({c.get("arxiv_id", "") for c in final_chunks})
    papers = {aid: _store.get_paper_metadata(aid) for aid in arxiv_ids if _store.get_paper_metadata(aid)}

    messages = build_messages(query, context_str)
    raw_answer = _llm.generate(messages, system=SYSTEM_PROMPT)

    chunk_ids = extract_cited_chunk_ids(raw_answer)
    citations = resolve_citations(chunk_ids, final_chunks, papers)

    from src.generation.citation_extractor import format_references
    rag = format_response(raw_answer, citations, final_chunks)

    answer = rag.answer
    if rag.references:
        answer += f"\n\n---\n**References**\n{rag.references}"

    history = history or []
    history.append({"role": "user", "content": query})
    history.append({"role": "assistant", "content": answer})
    return history, ""


# ── Tab 3: Knowledge Graph ───────────────────────────────────────────────────

def build_graph(selected_papers) -> str:
    """Extract triples from one or more selected papers and render a combined graph."""
    if not selected_papers:
        return "<p>Select at least one paper from the list.</p>"
    if isinstance(selected_papers, str):
        selected_papers = [selected_papers]

    from src.generation.llm_client import get_llm_client
    from src.graph.concept_extractor import extract_triples_from_paper
    from src.graph.graph_builder import KnowledgeGraph
    from src.graph.graph_exporter import export_graph_to_html

    # Triple extraction emits JSON for several chunks at once — give it a much
    # larger output budget than the default chat client so responses don't get
    # truncated mid-object (which produced the "Expecting ',' delimiter" errors).
    graph_llm = get_llm_client(max_tokens=8192)

    kg = KnowledgeGraph()
    total_triples = 0
    for arxiv_id in selected_papers:
        arxiv_id = arxiv_id.strip()
        if not arxiv_id or not _store.paper_exists(arxiv_id):
            continue
        chunks = _store.get_all_chunks(arxiv_id=arxiv_id)
        triples = extract_triples_from_paper(
            arxiv_id, chunks, graph_llm,
            max_chunks=15, batch_size=3, reps_per_batch=2,
        )
        kg.add_triples(triples)
        total_triples += len(triples)

    if total_triples == 0:
        return "<p>No triples extracted from the selected paper(s). Try different papers.</p>"

    return export_graph_to_html(kg, name="combined")


# ── Tab 4: Library ───────────────────────────────────────────────────────────

def get_library() -> str:
    rows = _store.get_all_chunks()
    if not rows:
        return "No papers ingested yet."
    ids = sorted({r["arxiv_id"] for r in rows})
    lines = []
    for aid in ids:
        meta = _store.get_paper_metadata(aid)
        if meta:
            authors = ", ".join(meta["authors"][:2])
            if len(meta["authors"]) > 2:
                authors += " et al."
            year = meta["published"].year if meta.get("published") else "?"
            lines.append(f"**{aid}** — {meta['title']} *({authors}, {year})*")
        else:
            lines.append(f"**{aid}**")
    return "\n\n".join(lines)


# ── Build UI ─────────────────────────────────────────────────────────────────

def build_ui() -> gr.Blocks:
    with gr.Blocks(title="ResearchPal") as demo:
        gr.Markdown("# 🔬 ResearchPal\nRAG over ArXiv papers — search, ingest, query, visualise.")

        with gr.Tabs():

            # ── Tab 1: Search & Ingest ────────────────────────────────────
            with gr.Tab("Search & Ingest"):
                with gr.Row():
                    with gr.Column(scale=1, min_width=300):
                        search_input = gr.Textbox(
                            label="Search ArXiv",
                            placeholder="e.g. attention mechanism transformers",
                        )
                        max_results = gr.Slider(1, 20, value=8, step=1, label="Max results")
                        search_btn = gr.Button("Search", variant="primary")
                        search_status = gr.Markdown()

                        results_checkboxes = gr.CheckboxGroup(
                            label="Results — ☑ check to select for ingestion",
                            choices=[],
                            interactive=True,
                        )
                        preview_dropdown = gr.Dropdown(
                            label="Preview abstract",
                            choices=[],
                            interactive=True,
                        )
                        ingest_btn = gr.Button("Ingest selected paper(s)", variant="secondary")
                        ingest_status = gr.Markdown()

                    with gr.Column(scale=2, min_width=500):
                        abstract_box = gr.Markdown(label="Abstract / Details")

                search_btn.click(
                    search_arxiv,
                    inputs=[search_input, max_results],
                    outputs=[results_checkboxes, preview_dropdown, search_status],
                )
                preview_dropdown.change(
                    show_abstract,
                    inputs=[preview_dropdown],
                    outputs=[abstract_box],
                )
                ingest_btn.click(
                    ingest_papers,
                    inputs=[results_checkboxes],
                    outputs=[ingest_status],
                )

            # ── Tab 2: Query ──────────────────────────────────────────────
            with gr.Tab("Query"):
                chatbot = gr.Chatbot(label="ResearchPal", height=500)
                with gr.Row():
                    query_input = gr.Textbox(
                        label="Ask a question",
                        placeholder="What is multi-head attention?",
                        scale=5,
                    )
                    send_btn = gr.Button("Send", variant="primary", scale=1)
                paper_selector = gr.CheckboxGroup(
                    label="Select ingested papers",
                    choices=_paper_list(),
                    interactive=True,
                )
                refresh_btn = gr.Button("Refresh papers")
                clear_btn = gr.Button("Clear chat")

                send_btn.click(
                    run_query,
                    inputs=[query_input, paper_selector, chatbot],
                    outputs=[chatbot, query_input],
                )
                query_input.submit(
                    run_query,
                    inputs=[query_input, paper_selector, chatbot],
                    outputs=[chatbot, query_input],
                )
                refresh_btn.click(
                    lambda: gr.CheckboxGroup(choices=_paper_list()),
                    outputs=[paper_selector],
                )
                clear_btn.click(lambda: ([], ""), outputs=[chatbot, query_input])

            # ── Tab 3: Knowledge Graph ────────────────────────────────────
            with gr.Tab("Knowledge Graph"):
                gr.Markdown("Select one or more ingested papers to build a combined concept graph.")
                graph_paper_selector = gr.CheckboxGroup(
                    label="Ingested papers",
                    choices=_paper_list(),
                    interactive=True,
                )
                with gr.Row():
                    graph_refresh_btn = gr.Button("Refresh papers")
                    graph_btn = gr.Button("Build Graph", variant="primary")
                graph_output = gr.HTML(label="Knowledge Graph")

                graph_refresh_btn.click(
                    lambda: gr.CheckboxGroup(choices=_paper_list()),
                    outputs=[graph_paper_selector],
                )
                graph_btn.click(
                    build_graph,
                    inputs=[graph_paper_selector],
                    outputs=[graph_output],
                )

            # ── Tab 4: Library ────────────────────────────────────────────
            with gr.Tab("Library"):
                refresh_btn = gr.Button("Refresh")
                library_output = gr.Markdown(value=get_library())
                refresh_btn.click(get_library, outputs=[library_output])

    return demo


if __name__ == "__main__":
    _css = """
#search_results_list {
    max-height: 380px;
    overflow-y: auto;
}
"""
    ui = build_ui()
    ui.launch(
        server_name="0.0.0.0",
        server_port=7860,
        share=False,
        theme=gr.themes.Soft(),
        css=_css,
    )
