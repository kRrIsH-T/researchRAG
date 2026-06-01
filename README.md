# ResearchPal

ResearchPal is a multi-document Retrieval-Augmented Generation (RAG) system for
searching, ingesting, querying, evaluating, and visualizing academic papers from
arXiv. It combines lexical and semantic retrieval, grounded LLM generation,
machine-readable citations, provider resilience, a REST API, and a Gradio UI.

The project is designed as an explainable RAG reference implementation: each
stage can be inspected independently, retrieval can run without spending LLM
quota, and evaluation reports retrieval, answer, citation, latency, token, cost,
and usable-record metrics separately.

## What the system does

- Searches arXiv and downloads selected papers.
- Extracts PDF text and splits it into overlapping, traceable chunks.
- Creates normalized 768-dimensional BGE embeddings and stores them in
  PostgreSQL with pgvector/HNSW indexing.
- Builds an in-memory BM25 index for exact terminology and acronym matching.
- Retrieves with BM25 and dense similarity, then combines both rankings with
  weighted Reciprocal Rank Fusion (RRF).
- Applies calibrated confidence gating, dynamic result counts, optional query
  expansion, neighbor expansion, reranking, and a TTL retrieval cache.
- Generates answers through Gemini and/or Anthropic with inline citations tied
  to real chunk IDs.
- Falls back between providers and exposes controlled errors for authentication,
  quota, timeout, and availability failures.
- Builds per-paper concept graphs and exports interactive PyVis HTML.
- Benchmarks retrieval on human-labelled QASPER evidence and evaluates answer
  correctness, citation quality, latency, token usage, and estimated cost.
- Stores durable ingestion-job state and explicit user feedback.

## High-level design

```mermaid
flowchart TD
    User["User or client"] --> UI["Gradio UI"]
    User --> API["FastAPI /api/v1"]

    subgraph Ingestion["Ingestion pipeline"]
        Search["arXiv search and metadata"] --> PDF["PDF download"]
        PDF --> Parse["PDF text parsing and cleanup"]
        Parse --> Chunk["Recursive 512-token chunks with overlap"]
        Chunk --> DocEmbed["BGE document embeddings"]
        Chunk --> Lexical["BM25 index"]
        DocEmbed --> VectorStore["pgvector embeddings"]
        Chunk --> PaperStore["PostgreSQL papers and chunks"]
        JobStore["Durable ingestion jobs"]
    end

    UI --> Search
    API --> Search

    subgraph Retrieval["Retrieval pipeline"]
        Question["Question and optional paper filter"] --> DynamicK["Dynamic k"]
        DynamicK --> Dense["BGE query embedding and dense search"]
        DynamicK --> BM25["BM25 lexical search"]
        PaperStore --> Dense
        PaperStore --> BM25
        VectorStore --> Dense
        Lexical --> BM25
        Dense --> Fusion["Weighted reciprocal-rank fusion"]
        BM25 --> Fusion
        Fusion --> Calibration["Confidence calibration and gating"]
        Calibration --> Optional["Optional reranker and neighbor expansion"]
        Optional --> Ranked["Stable ranked chunks and retrieval cache"]
    end

    API --> Question
    UI --> Question

    subgraph Generation["Grounded generation pipeline"]
        Ranked --> Context["Deduplicate, preserve rank, enforce token budget"]
        Context --> Prompt["Grounded prompt with valid chunk IDs"]
        Prompt --> Router["Resilient LLM router"]
        Router --> Gemini["Gemini"]
        Router --> Claude["Anthropic Claude"]
        Router --> Controls["Fallback, retries, circuit breakers, quotas"]
        Gemini --> Answer["Answer with citations"]
        Claude --> Answer
        Answer --> Resolve["Resolve and format citations"]
        Resolve --> Response["JSON response or SSE stream"]
    end

    subgraph Graph["Knowledge-graph pipeline"]
        PaperStore --> Triple["LLM concept and relation extraction"]
        Triple --> NetworkX["NetworkX directed graph"]
        NetworkX --> PyVis["Interactive PyVis HTML"]
    end

    subgraph Evaluation["Evaluation pipeline"]
        QASPER["QASPER human evidence"] --> RetrievalEval["Precision, Recall, Hit Rate, NDCG, MRR, MAP"]
        EvalSet["Reference answers and saved runs"] --> GenerationEval["F1, EM, ROUGE-L, semantic correctness"]
        GenerationEval --> CitationEval["Citation precision, coverage, support"]
        RetrievalEval --> Report["JSON and terminal reports with usable_records"]
        CitationEval --> Report
        Response --> GenerationEval
    end

    API --> Feedback["Query feedback table"]
    API --> Graph
    API --> Evaluation
```

The FastAPI service uses the central `HybridRetriever`. The Gradio application
calls the same lower-level ingestion, storage, generation, and graph components
directly. Consequently, API behavior is the canonical path for retrieval cache,
provider health, controlled API errors, and feedback endpoints.

## Pipeline details

### 1. Ingestion

1. `ArxivFetcher` retrieves metadata and downloads the PDF while respecting
   arXiv request delays and retrying transient HTTP errors.
2. `PDFParser` extracts and cleans text and stores a processed representation.
3. `RecursiveChunker` splits the text at paragraphs, lines, sentences, and
   words. The defaults are approximately 512 tokens with 64-token overlap.
4. `BGEEmbedder` encodes each chunk with `BAAI/bge-base-en-v1.5` into a
   normalized 768-dimensional vector.
5. `PGVectorStore` upserts paper metadata, chunks, and embeddings. PostgreSQL
   uses an HNSW cosine index for vector search.
6. The in-memory BM25 index is updated immediately. At API startup it is rebuilt
   from all stored chunks.
7. API ingestion runs as a background task and records `queued`, `running`,
   `completed`, `partial`, or `failed` state in `ingestion_jobs`.

### 2. Retrieval

The query path chooses `k` from question complexity, unless the caller supplies
an override. Both retrieval branches receive the same optional paper filter.

- BM25 handles exact words, identifiers, acronyms, and rare technical terms.
- Dense search prefixes queries with the BGE retrieval instruction and performs
  cosine search over pgvector.
- Both branches retrieve `candidate_multiplier * k` candidates.
- Weighted RRF combines ranks without requiring incomparable BM25 and cosine
  scores to share a scale:

  ```text
  score(document) = sum(weight_source / (rrf_k_constant + rank_source))
  ```

- Scores are calibrated, weak results are gated, and the original fused order
  is retained when full chunk records are fetched from PostgreSQL.
- Optional cross-encoder reranking, query expansion, and neighboring chunks are
  supported but disabled by default because the checked-in ablation did not
  improve held-out ranking quality.
- A keyed TTL cache reduces repeated-query latency and exposes cache statistics
  through `/healthz`.

The tuned defaults are RRF `k=20`, BM25 weight `0.75`, dense weight `1.0`,
confidence threshold `0.30`, and candidate multiplier `3`.

### 3. Grounded answer generation

Ranked chunks are deduplicated without losing fused order and truncated to a
context token budget. The prompt includes the real 32-character chunk IDs and
requires the model to cite only those IDs. Grouped citations are parsed,
validated against the supplied context, converted to public numbered citations,
and returned with paper metadata and a references block.

Non-streaming responses include the chosen provider/model, retrieval latency,
token usage when the provider reports it, and estimated cost when pricing is
configured. Streaming responses use Server-Sent Events (SSE).

### 4. Provider reliability

`ResilientLLMClient` routes across the configured provider order, normally
Gemini followed by Anthropic. It includes:

- provider fallback;
- retries in the provider clients for transient failures and timeouts;
- per-provider circuit breakers with configurable recovery windows;
- optional local per-minute and per-day quota counters;
- propagation of provider `Retry-After` values;
- global usage and estimated-cost accounting;
- provider, circuit, quota, and usage visibility in `/healthz`.

The API maps failures to stable responses: quota to HTTP 429, provider
authentication/unavailability to 503, timeout to 504, and other provider errors
to 502. The service can start with no LLM key, allowing ingestion and retrieval
inspection; generation then returns a controlled unavailable-provider error.

### 5. Knowledge graph

For an ingested paper, representative chunks are sent to the configured resilient
LLM for concept-relation triple extraction. `KnowledgeGraph` stores the triples
in a directed NetworkX graph and `graph_exporter` renders an interactive PyVis
document. The standalone exporter and API route both inject the configured LLM;
PyVis options are serialized with `json.dumps()`.

### 6. Evaluation and feedback

The evaluation harness keeps retrieval and generation measurements separate so
a good answer cannot hide poor evidence ranking, and vice versa. Invalid or
failed rows are not silently averaged: every report includes `total_records`,
`usable_records`, `skipped_records`, and per-record errors where applicable.

The feedback endpoints store 1-5 ratings and notes, making it possible to build
a future production evaluation set from real failure cases.

## Evaluation results

### Benchmark scope

The primary retrieval benchmark is **QASPER v0.3**, whose evidence passages are
labelled by humans. Parameter selection used 50 questions from 12 training
papers. Final retrieval metrics were calculated on a separate held-out set of 35
questions from 12 development papers; all 35 records were usable. The mapping
from QASPER evidence text to benchmark chunks succeeded for 98.68% of evidence.

The exported development set contains 888 usable human-labelled questions from
281 papers, but the checked-in tuned held-out run is the smaller 35-question
subset above. It should therefore be treated as a reproducible project benchmark,
not a claim of state-of-the-art performance on the full QASPER development set.

### Held-out retrieval metrics

| Metric | @1 | @3 | @5 | @10 | What it measures |
|---|---:|---:|---:|---:|---|
| Hit Rate | 28.57% | 60.00% | 65.71% | 77.14% | Queries with at least one relevant evidence chunk in the top `k` |
| Precision | 28.57% | 22.86% | 17.14% | 12.86% | Fraction of retrieved top-`k` chunks that are relevant |
| Recall | 18.29% | 34.00% | 41.71% | 57.76% | Fraction of all labelled evidence chunks found in the top `k` |
| NDCG | 26.67% | 33.16% | 35.30% | 41.92% | Ranking quality with stronger credit for relevant chunks near the top |

| Aggregate metric | Value | Usable records | Meaning |
|---|---:|---:|---|
| MRR | 44.93% | 35 / 35 | How early the first relevant chunk appears |
| MAP | 32.42% | 35 / 35 | Precision across every position where relevant evidence appears |
| Evidence match rate | 98.68% | Train + held-out evidence | Human evidence spans successfully mapped to benchmark chunks |

### Historical answer and citation metrics

These values were recomputed from 10 saved answers for arXiv `1706.03762`,
*Attention Is All You Need*. They measure the current evaluator over a historical
generation artifact; they are not a full QASPER answer-generation benchmark.

| Metric | Value | Usable records | Interpretation |
|---|---:|---:|---|
| Answer token F1 | 33.98% | 10 / 10 | Token overlap with a reference answer |
| Exact match | 0.00% | 10 / 10 | Normalized answers identical to the reference; strict for long-form answers |
| ROUGE-L F1 | 26.39% | 10 / 10 | Longest-sequence overlap with the reference |
| Semantic similarity | 87.62% | 10 / 10 | Embedding similarity to the reference answer |
| Answer correctness | 60.80% | 10 / 10 | Equal-weight combination of token F1 and semantic similarity |
| Citation precision | 100.00% | 10 / 10 | Cited chunk IDs that resolve to supplied evidence |
| Citation coverage | 94.29% | 10 / 10 | Substantive answer sentences that include a citation |
| Citation support | 72.35% | 10 / 10 | Semantic support between cited sentences and cited chunks |
| Mean latency | 10.775 s | 10 / 10 | Mean historical end-to-end generation time |
| P50 latency | 4.920 s | 10 / 10 | Median historical generation time |
| P95 latency | 37.980 s | 10 / 10 | Historical tail latency |
| Token usage | Not available | 0 / 10 | The saved artifact predates provider usage capture |
| Estimated cost | Not available | 0 / 10 | The saved artifact predates cost metadata |

New live provider calls capture input/output/total tokens, latency, and estimated
cost. Costs remain unavailable unless the provider returns usage and the matching
per-million-token prices are configured.

Answer relevance is implemented as an optional 1-5 LLM-judge utility in
`eval/faithfulness_eval.py`. It is not included in the primary tables above
because the reproducible checked-in reports use reference-based correctness and
citation support, while an LLM-judge score depends on provider availability and
judge-model choice.

### Reranker ablation

A fixed 15-question, 6-paper comparison showed the generic MS MARCO
cross-encoder reduced both quality metrics while increasing mean latency:

| Configuration | NDCG@10 | MAP | Mean retrieval latency |
|---|---:|---:|---:|
| Fused BM25 + dense | 46.59% | 39.24% | 79 ms |
| With cross-encoder reranker | 43.78% | 36.94% | 1,617 ms |

This is why reranking remains a feature flag rather than a default.

## Repository layout

```text
researchRAG/
|-- app.py                         # Gradio application
|-- launch_app.py                  # Gradio launcher with optional port argument
|-- configs/settings.py            # Environment-backed configuration
|-- docker/postgres/init.sql       # pgvector schema and feature tables
|-- docs/EVALUATION.md             # Detailed evaluation notes
|-- eval/                           # Metrics, QASPER adapter, tuning, reporting
|-- scripts/                        # Ingestion, graph export, metric recomputation
|-- src/api/                        # FastAPI app, schemas, routers, error handling
|-- src/generation/                 # LLM clients, resilience, prompts, citations
|-- src/graph/                      # Triple extraction and graph visualization
|-- src/ingestion/                  # arXiv fetch, parse, chunk, embed, persistence
|-- src/retrieval/                  # BM25, dense search, fusion, gating, reranking
|-- data/eval/                      # Checked-in benchmark reports and human labels
|-- docker-compose.yml              # Local PostgreSQL/pgvector service
|-- requirements*.txt               # Runtime and development dependencies
`-- pyproject.toml                  # Package and tool configuration
```

## Quick start

### Prerequisites

- Python 3.11 or newer
- Docker with Docker Compose, or PostgreSQL with the pgvector extension
- A Gemini key, Anthropic key, or both for answer generation and graph extraction
- Several GB of disk/memory for PyTorch and sentence-transformer models

### Install

```bash
git clone <repository-url>
cd researchRAG
python -m venv .venv
```

Activate the environment:

```powershell
# Windows PowerShell
.\.venv\Scripts\Activate.ps1
```

```bash
# Linux or macOS
source .venv/bin/activate
```

Install dependencies and create local configuration:

```bash
pip install -r requirements.txt
pip install -r requirements-dev.txt
cp .env.example .env
```

On PowerShell, use `Copy-Item .env.example .env` instead of `cp` if preferred.
Set at least one of `GEMINI_API_KEY` or `ANTHROPIC_API_KEY` in `.env` for
generation. Never commit `.env`.

Start PostgreSQL:

```bash
docker compose up -d postgres
```

The initialization script creates pgvector, paper/chunk/embedding tables, an
HNSW index, ingestion-job state, and feedback storage. Small feature migrations
are also applied idempotently when `PGVectorStore` connects.

### Run the REST API

```bash
uvicorn src.api.main:app --reload --host 0.0.0.0 --port 8000
```

- OpenAPI UI: `http://localhost:8000/docs`
- Health and runtime statistics: `http://localhost:8000/healthz`

### Run the Gradio UI

```bash
python launch_app.py 7860
```

Open `http://localhost:7860`. The optional positional argument is the port; its
launcher default is 8000, so pass 7860 when the FastAPI service is also running.
The UI has Search & Ingest, Query, Knowledge Graph, and Library tabs.

## REST API

All feature routes use the `/api/v1` prefix.

| Method | Route | Purpose |
|---|---|---|
| `GET` | `/healthz` | Database, BM25, provider/circuit/quota, retrieval-cache, usage, and cost health |
| `POST` | `/api/v1/ingest` | Queue one to twenty arXiv IDs for ingestion |
| `GET` | `/api/v1/ingest/jobs/{job_id}` | Read durable ingestion progress and failures |
| `POST` | `/api/v1/query` | Run retrieval and grounded generation; optionally stream with SSE |
| `POST` | `/api/v1/query/retrieve` | Inspect ranked evidence without using an LLM |
| `POST` | `/api/v1/query/verify-citations` | Score citation validity, coverage, and support |
| `POST` | `/api/v1/query/feedback` | Store a 1-5 answer rating and optional notes |
| `GET` | `/api/v1/query/feedback/summary` | Return feedback count, mean rating, and low-rating count |
| `GET` | `/api/v1/eval` | Run the configured JSONL evaluation and optionally save a report |
| `GET` | `/api/v1/graph/{paper_id}` | Extract and return an interactive graph for an ingested paper |

Example ingestion:

```bash
curl -X POST http://localhost:8000/api/v1/ingest \
  -H "Content-Type: application/json" \
  -d '{"arxiv_ids":["1706.03762"],"force_reindex":false}'
```

Example retrieval-only inspection:

```bash
curl -X POST http://localhost:8000/api/v1/query/retrieve \
  -H "Content-Type: application/json" \
  -d '{"query":"Why is multi-head attention useful?","paper_ids":["1706.03762"],"k":10}'
```

Example generated answer:

```bash
curl -X POST http://localhost:8000/api/v1/query \
  -H "Content-Type: application/json" \
  -d '{"query":"Why is multi-head attention useful?","paper_ids":["1706.03762"],"stream":false}'
```

For streaming, set `"stream": true`; the response is an SSE stream ending in
`data: [DONE]`, or an `error` event if a provider fails after streaming starts.

## Configuration

Configuration is loaded from `.env` by `configs/settings.py`. Important groups:

| Variables | Purpose | Default behavior |
|---|---|---|
| `GEMINI_API_KEY`, `ANTHROPIC_API_KEY` | Provider credentials | Both optional at startup |
| `GEMINI_MODEL`, `LLM_PROVIDER_ORDER` | Model and fallback order | `gemini-2.5-flash`, then Anthropic |
| `LLM_CIRCUIT_*` | Failure threshold and recovery | 3 failures, 60 seconds |
| `LLM_MINUTE_REQUEST_LIMIT`, `LLM_DAILY_REQUEST_LIMIT` | Local quota guards | `0` disables each limit |
| `*_COST_PER_MILLION` | Configurable cost estimation | Gemini `0`; Anthropic input `3`, output `15` USD |
| `POSTGRES_*` | Database connection | Matches `docker-compose.yml` |
| `DATA_RAW_DIR`, `DATA_PROCESSED_DIR`, `EVAL_SET_PATH` | Local artifacts and evaluation input | Under `data/` |
| `EMBEDDER_DEVICE`, `EMBEDDER_BATCH_SIZE` | Embedding runtime | CPU, batch 32 |
| `RRF_K_CONSTANT`, `BM25_WEIGHT`, `DENSE_WEIGHT` | Fusion parameters | `20`, `0.75`, `1.0` |
| `CONFIDENCE_THRESHOLD`, `RETRIEVAL_CANDIDATE_MULTIPLIER` | Gating and candidate breadth | `0.30`, `3` |
| `K_MIN`, `K_BASE`, `K_MAX` | Dynamic result range | `5`, `10`, `20` |
| `QUERY_EXPANSION_ENABLED`, `RERANKER_ENABLED`, `NEIGHBOR_WINDOW` | Optional retrieval features | Disabled, disabled, `0` |
| `RETRIEVAL_CACHE_TTL_SECONDS` | Query-result cache | 300 seconds |
| `CLAUDE_MAX_TOKENS`, `CLAUDE_TEMPERATURE` | Generation defaults shared by clients | 2048, 0.2 |
| `CORS_ORIGINS` | Allowed browser origins | Local development origins |

See `.env.example` for the complete list.

## Running evaluations

Export all usable human-labelled QASPER development questions:

```bash
python -m eval.qasper --split dev --output data/eval/qasper_dev_human.jsonl
```

The command downloads QASPER v0.3 into `data/benchmarks/qasper` when necessary.

Tune on train papers and evaluate once on held-out development papers:

```bash
python -m eval.qasper_benchmark \
  --train-papers 12 \
  --dev-papers 12 \
  --max-train-questions 50 \
  --max-dev-questions 35 \
  --output data/eval/qasper_benchmark_tuned.json
```

Re-run the checked-in parameters without grid search:

```bash
python -m eval.qasper_benchmark --fixed --output data/eval/qasper_benchmark_fixed.json
```

Run the API-backed evaluation set:

```bash
curl "http://localhost:8000/api/v1/eval?eval_path=data/eval/eval_set.jsonl&output_path=data/eval/latest_api_eval.json"
```

Recompute current answer/citation metrics over the saved historical artifact:

```bash
python scripts/recompute_historical_eval.py
```

More methodology and artifact details are in `docs/EVALUATION.md`.

## Standalone utilities

```bash
# Batch ingest IDs listed one per line
python scripts/ingest_batch.py --file paper_ids.txt --workers 4

# Export an ingested paper's concept graph
python scripts/export_graph.py --paper 1706.03762 --output graph.html

# Seed the database with the script's configured examples
python scripts/seed_db.py
```

## Development and verification

```bash
pytest -q
ruff check .
black --check .
mypy src eval configs
```

The current local suite contains unit tests for the implemented metrics and
pipeline behavior. External provider and arXiv availability should be tested
separately because they depend on credentials, quotas, and network state.

## Known limitations and next improvements

- The checked-in tuned retrieval result uses 35 held-out questions, not all 888
  exported development questions. A full run with confidence intervals would
  make the benchmark more conclusive.
- The historical generation result contains 10 answers from one paper and lacks
  original token/cost metadata. A larger multi-paper live benchmark is needed.
- QASPER ranking evaluation uses an in-memory adapter over QASPER paragraphs to
  isolate retrieval quality; it does not include PostgreSQL/API network latency.
- The generic MS MARCO reranker did not transfer well to scientific evidence.
  A scientific-domain reranker trained on QASPER evidence pairs is a better next
  experiment.
- Section-, table-, equation-, and figure-aware chunking could improve evidence
  boundaries and citation support.
- Query decomposition could improve multi-hop and comparison questions.
- Sentence-level citation verification followed by targeted regeneration could
  reduce unsupported answer clauses.
- FastAPI background tasks are process-local. A durable external worker queue is
  preferable for multi-instance production deployment even though job state is
  stored in PostgreSQL.
- Authentication, per-user authorization, request rate limiting, and production
  observability are not included.


