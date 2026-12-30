# ALS RAG Observability Dashboard

Run this dashboard in a separate folder:

```powershell
.\.venv\Scripts\python.exe -m observability_web.server
```

Open:

```text
http://127.0.0.1:8010
```

The dashboard shows:

- request timeline and session filtering
- semantic-cache hit or miss status and similarity threshold
- personal-information redaction events
- input and prompt guardrail decisions
- document retrieval and rerank counts
- model selection, retries, and fallback attempts
- output guardrail decisions
- the answer, model, cache state, and sources

The test console calls the real conversation pipeline. Personal information is redacted before cache lookup, memory, retrieval, reranking, and model prompt generation. Output guardrails also redact detected email, phone, SSN, card, and IP values before answers are cached or shown.
