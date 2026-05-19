# Evaluation and tuning

ResearchPal evaluates retrieval and generation independently so unavailable LLM quota cannot
silently turn retrieval records into zeros. Every report contains `total_records`,
`usable_records`, and `skipped_records`; generation additionally reports per-record errors and
the number of records with real provider usage/cost metadata.

## Metrics

- Retrieval: Hit Rate, Precision, Recall, graded NDCG at 1/3/5/10, MRR, MAP, and mean/p50/p95 latency.
- Answers: normalized exact match, token F1, ROUGE-L F1, embedding similarity, and answer correctness
  (equal-weight token F1 and embedding similarity).
- Citations: cited-ID precision, sentence coverage, and semantic claim-to-evidence support.
- Operations: generation mean/p50/p95 latency, input/output/total tokens, and provider-estimated cost.

NDCG uses `2^relevance - 1` gain and log2 discount. MAP averages per-question average precision over
only records with human relevant chunk IDs.

## Human-labelled benchmark

The reproducible corpus is QASPER v0.3. Its evidence paragraphs were selected by human annotators,
separately from the people who wrote the questions. The loader matches those paragraphs to stable
chunk IDs and preserves the number of annotators selecting each paragraph as graded relevance.

Export the complete held-out human set (currently 888 usable questions over 281 papers):

```powershell
.\.venv\Scripts\python.exe -m eval.qasper --split dev --output data\eval\qasper_dev_human.jsonl
```

Tune on train papers and evaluate once on disjoint dev papers:

```powershell
.\.venv\Scripts\python.exe -m eval.qasper_benchmark `
  --train-papers 12 --dev-papers 12 `
  --max-train-questions 60 --max-dev-questions 60 `
  --output data\eval\qasper_benchmark_tuned.json
```

The checked-in defaults came from the training grid only: RRF `20`, BM25 weight `0.75`, dense
weight `1.0`, confidence threshold `0.30`, candidate multiplier `3`, and query expansion disabled.
The disjoint 35-record dev slice achieved Hit@5 `0.6571`, Recall@10 `0.5776`, NDCG@10 `0.4192`,
MRR `0.4493`, and MAP `0.3242`. The evidence-to-chunk match rate was `0.9868`.

Use `--fixed --reranker` to measure the optional cross-encoder without leaking dev results into
parameter selection. Reranking is disabled by default until its quality gain justifies its model
download, memory, and CPU latency.

On the paired post-fix validation slice (15 held-out questions), the cross-encoder reduced
NDCG@10 from `0.4659` to `0.4378` and MAP from `0.3924` to `0.3694`, while mean retrieval latency
rose from `0.079` to `1.617` seconds. It therefore remains available but disabled by default.

## API evaluation and diagnostics

`GET /api/v1/eval` runs the central retriever and generator and writes a JSON report. It records
provider failures as skipped generation records rather than fabricating scores.

Useful operational endpoints:

- `POST /api/v1/query/retrieve`: inspect ranked evidence without using LLM quota.
- `POST /api/v1/query/verify-citations`: validate numbered or raw chunk citations.
- `POST /api/v1/query/feedback`: store a 1-5 human rating for future error analysis.
- `GET /api/v1/query/feedback/summary`: monitor collected feedback.
- `GET /api/v1/ingest/jobs/{job_id}`: inspect durable background-ingestion progress.
- `GET /healthz`: database, provider circuits/quotas, retrieval cache/latency, and token/cost totals.

Provider prices are configuration, not constants: set each `*_COST_PER_MILLION` value for the
specific model/account. Reports expose `cost_usable_records` so an unset price is never presented
as a measured zero-dollar cost.
