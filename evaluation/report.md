# CodeLens Lightweight Evaluation

- Dataset: 20 independently source-grounded questions
- Repositories: Flask (10), Web-Scraping-API (10)
- Answer model: `nvidia/nemotron-3.5-super-vl:free`
- Judge model: `z-ai/glm-5.3:free`
- Final context: at most 5 chunks / 12000 source characters
- Each question ran independently without conversation history.
- Retrieval metrics include retrieval-only completions; answer correctness and response times include only successful answer-generation calls.

## Aggregate results

Answer-generation coverage: Vector RAG 20/20; Hybrid RAG 20/20; Graph-enhanced RAG 20/20.
Judge coverage: Vector RAG 20/20; Hybrid RAG 20/20; Graph-enhanced RAG 20/20 (60/60 total).
Full response-time coverage: Vector RAG 12/20; Hybrid RAG 12/20; Graph-enhanced RAG 11/20. Resumed generations are excluded because retrieval was not repeated.

| Metric | Vector RAG | Hybrid RAG | Graph-enhanced RAG |
|---|---:|---:|---:|
| Precision@5 | 0.290 | 0.260 | 0.270 |
| Recall@5 | 0.776 | 0.731 | 0.756 |
| Average answer correctness (/5) | 4.500 | 4.550 | 4.400 |
| Average response time (seconds) | 18.839 | 20.591 | 17.030 |

## Per-repository results

### Web-Scraping-API

| Metric | Vector | Hybrid | Graph |
|---|---:|---:|---:|
| Precision@5 | 0.300 | 0.260 | 0.280 |
| Recall@5 | 1.000 | 0.917 | 0.967 |
| Correctness (/5) | 5.000 | 4.700 | 4.900 |
| Response time (s) | 6.466 | 7.118 | 9.878 |

### flask

| Metric | Vector | Hybrid | Graph |
|---|---:|---:|---:|
| Precision@5 | 0.280 | 0.260 | 0.260 |
| Recall@5 | 0.552 | 0.545 | 0.545 |
| Correctness (/5) | 4.000 | 4.400 | 3.900 |
| Response time (s) | 21.314 | 23.286 | 17.745 |

## Graph expansion examples

Examples are determined by comparing the graph and hybrid retrieval matches against the same source-ground-truth chunks.

- **Improved** (`WS-07`, Web-Scraping-API): Recall@5 changed by +0.500. Trace the dynamic API path and identify what content it returns from the browser.
- **Reduced:** no negative Recall@5 change was observed.
- **No recall change** (`FL-01`, flask): both Recall@5 values were 0.500. What is Flask's WSGI request lifecycle, including the exception path and guaranteed cleanup?
- **No recall change** (`FL-02`, flask): both Recall@5 values were 0.000. When does Flask match a URL and invoke a view, and how is automatic OPTIONS handled?
- **No recall change** (`FL-03`, flask): both Recall@5 values were 1.000. What processing surrounds normal view dispatch in full_dispatch_request?

## Failures and limitations

- 1 completed generation record(s) had an empty answer body; they remain completed, are not regenerated, and will be judged as empty responses.
- No per-question retrieval or generation error is currently recorded.

Retrieval metrics use source-path, symbol, and line-overlap matching against manually prepared expected chunk boundaries. Precision denominator is fixed at five, including when fewer results are returned. Response time includes query embedding plus retrieval and generation for successfully generated answers; embedding vectors are reused across modes. Judge calls and pacing delays are excluded. Response-time means are partial because provider limits prevented generation for every question. Results are specific to these indexes, questions, models, and this run; they are not a general performance claim.

## Measured conclusion

On this dataset, **Vector RAG** had the highest Recall@5 (0.776) and Precision@5 (0.290). This is a retrieval-only conclusion for these questions.

## Resuming

When OpenRouter's free-model quota is available, run `uv run python -m evaluation.run_evaluation --judge-existing --judge-model z-ai/glm-5.3:free` to continue scoring pending generated answers; this model has already passed verification. Run `uv run python -m evaluation.run_evaluation --resume-generation` to generate missing answers from saved retrieval results without repeating retrieval. Both commands save progress after each attempt and stop on quota errors.
