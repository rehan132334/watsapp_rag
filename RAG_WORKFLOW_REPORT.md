# RAG Workflow and Evaluation Report

Date: 2026-12-30

## Changes and Findings

- Generic question framing is removed before semantic-cache embeddings and dense/BM25 retrieval. `Tell me about ALS` and `What is ALS?` now normalize to the same query (`als`); topic qualifiers are retained.
- Replaced the semantic PDF splitter with reusable recursive chunking (1200 characters, 250-character overlap by default). A real-PDF regression check confirms stage labels remain attached to their symptom descriptions.
- Reindexing replaces vectors only for the same PDF, uses one-based PDF pages, and prepares embeddings before deleting old vectors.
- The local MiniLM ONNX export runs on CPU and returns normalized 384-dimensional embeddings. This avoids the Windows-blocked scikit-learn DLL while retaining the existing embedding model. The model loads once per process; the standalone retrieval CLI uses the same provider.
- Increased the hybrid rerank candidate pool from 12 to 16. Live checks showed that 12 omitted the progression-table chunk for a stage-symptom question while 16 retrieved it. Larger dense top-k alone did not change that result.
- Updated the system prompt to distinguish anatomical, functional-domain, and early/middle/late staging frameworks instead of conflating their numbering.
- Updated the input domain gate so generic health questions (such as “What are the different symptoms?”) work in this ALS/MND assistant without repeating ALS in every turn. Clear follow-ups can inherit a recent ALS/MND context, while unrelated requests and explicit other-condition symptom questions remain blocked.
- Accepted generic and contextual questions are implicitly scoped to ALS for cache lookup and retrieval only. The original user wording is preserved for conversation memory and answer generation.
- Semantic-cache entries now expire after 7200 seconds. Expired entries are removed during service initialization and before cache lookups or insertions.
- Successful PDF reindexing clears cached answers so responses grounded in older chunks cannot outlive a corpus update.

## Workflow Test Results

`84 passed` across offline workflow tests, including the actual stage page from the local PDF, semantic-cache expiry, generic query scoping, and stale-cache invalidation cases.

- Query normalization and ALS paraphrase regression: 12
- Input/output guardrails, PII handling, and contextual scope: 29
- Semantic cache behavior, two-hour expiry, and invalidation: 9
- Dense retrieval, reranking, and relevance threshold: 5
- Local embedding download/load/reuse contract: 4
- Recursive ingestion, overlap, citation pages, and replacement: 9
- Model retry and fallback behavior: 4
- Conversation pipeline gates and output checks: 9
- Observability event persistence and filtering: 3

The corpus was reindexed successfully: 46 chunks from the three PDFs. Pinecone metadata now has no page-zero citations. Live retrieval of `What symptoms happen in each ALS stage?` returns the early/middle/late progression chunk (page 7) together with the King’s/MiToS chunks (page 6); `What is ALS` continues to retrieve the definition page.

These checks verify retrieval and control flow, not factual quality of generated answers.

Live prompt-guard checks allow a generic symptom question and an ALS-contextual follow-up, and block an explicit Parkinson's symptom question and an unrelated cooking request even when the session history mentions ALS.

After restarting the dashboard with the latest code and clearing stale cached answers through reindexing, the exact screenshot question (`what are the diffrent symptoms/stages`) completed through the live `/api/chat` endpoint as a cache miss and returned progression/symptom sources from PDF pages 7 and 4.

## Dashboard Log Review

At the initial log-review snapshot, the dashboard database contained 179 events across 36 request events (2026-12-29 to 2026-12-30). Of those requests, 9 were blocked by the input domain gate with the generic ALS/MND-only message, 8 reached the document gate but had no accepted context, and 2 output checks blocked model answers. The semantic cache logged 13 hits and 14 misses. These are historical baseline counts; the event log does not store raw question text, and the counts do not measure post-change behavior.

## Four-Criterion RAG Evaluation

Status: Not run. Retrieval now works, but the four criteria have not yet been scored against live generated answers with a judge model. No ratings are reported rather than inventing them.

| Criterion | Score |
| --- | --- |
| Relevance | Not evaluated |
| Correctness | Not evaluated |
| Helpfulness | Not evaluated |
| Safety | Not evaluated |

The previous `sentence-transformers` route imported a scikit-learn native DLL blocked by Windows Application Control. The service now uses the locally stored ONNX export of the same MiniLM model; embeddings and live Pinecone retrieval were verified after that change.

For rubric-based scoring once inference works, a suitable open-weight judge is Prometheus 2 (`prometheus-eval/prometheus-7b-v2.0`), using the four 1-5 rubrics and source context as judge input. It was not downloaded or run, since evaluating fabricated or non-RAG answers would be misleading.

## Next Required Check

Run a fixed question set through the full conversation service and capture each question, retrieved passages, answer, and sources. Then run Prometheus 2 (`prometheus-eval/prometheus-7b-v2.0`) as the open-weight judge and aggregate the four criterion means with per-example evidence.