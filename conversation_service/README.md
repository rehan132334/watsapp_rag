# ALS/MND Conversation Service

## Download and Store the Embedding Model Once

```powershell
.\.venv\Scripts\python.exe -m conversation_service.main --download-model
```

The model is stored in `conversation_service/models/all-MiniLM-L6-v2`. Its local ONNX export runs on CPU and is not loaded into memory until the first relevant question that needs semantic cache or document retrieval. The loaded instance is reused for later questions in the same process.

## Rebuild the PDF Index

From the repository root, rebuild the default `documents/*.pdf` set with recursive, overlap-aware chunks:

```powershell
.\.venv\Scripts\python.exe -m conversation_service.ingestion
```

The ingestion command replaces the existing vectors for each PDF by its file name and stores one-based PDF page numbers for citations. The default chunk size is 1200 characters with 250 characters of overlap. Both can be tuned with `RAG_CHUNK_SIZE` and `RAG_CHUNK_OVERLAP`, or passed as `--chunk-size` and `--chunk-overlap` options. The notebook in `data_storing/chunking.ipynb` calls this same command rather than maintaining a separate indexing implementation.

The command needs `PINECONE_API_KEY` and the local embedding model files. If embedding fails, existing vectors for that PDF are not deleted. Each successfully reindexed PDF clears the semantic cache so answers backed by older chunks are not reused.

For persistent weight loading, start one server process:

```powershell
.\.venv\Scripts\python.exe -m conversation_service.main --server --preload-model --host 127.0.0.1 --port 8001
```

Send a question while the server remains running:

```powershell
Invoke-RestMethod -Uri "http://127.0.0.1:8001/ask" -Method Post -ContentType "application/json" -Body '{"session_id":"demo","query":"What are common early ALS symptoms?","model":"openai/gpt-oss-20b"}'
```

## Run

```powershell
python -m conversation_service.main
```

Single query:

```powershell
python -m conversation_service.main --session demo --query "What are common early ALS symptoms?"
```

Select a preferred Groq model:

```powershell
python -m conversation_service.main --model openai/gpt-oss-20b
```

Available preferred/fallback models:

- `openai/gpt-oss-120b`
- `openai/gpt-oss-20b`
- `qwen/qwen3.8-27b`

Check whether the persistent process has loaded embedding weights:

```powershell
Invoke-RestMethod -Uri "http://127.0.0.1:8001/health"
```

## Flow

1. Semantic cache lookup at 0.90 similarity; entries expire after two hours and are purged at startup and cache access.
2. Prompt-injection and domain guardrails.
3. Dense Pinecone retrieval plus BM25 fusion.
4. Pinecone reranking and document relevance threshold.
5. Groq answer generation with persistent session summary and five recent messages.
6. Output guardrails.

Generic health questions about symptoms, stages, progression, treatment, and related topics are interpreted within the ALS/MND scope. Clear follow-up questions can use recent ALS/MND conversation context; unrelated requests and questions explicitly about another condition remain out of scope.

Persistent memory and semantic cache are stored in `conversation_service/data/` and excluded from Git.

## Option 1: Run with Twilio WhatsApp Sandbox (Easiest Free Setup)

1. Create a free Twilio account, open **Messaging > Try it out > Send a WhatsApp message**, and note your `TWILIO_ACCOUNT_SID`, `TWILIO_AUTH_TOKEN`, and the sandbox join code (e.g. `join <word>`).
2. Add `TWILIO_ACCOUNT_SID`, `TWILIO_AUTH_TOKEN`, and `TWILIO_WHATSAPP_NUMBER=whatsapp:+14155238886` to `.env`.
3. Start the server:

```powershell
uv run uvicorn conversation_service.whatsapp_webhook:app --host 0.0.0.0 --port 8000
```

4. Expose port `8000` with `ngrok`:

```powershell
ngrok http 8000
```

5. In Twilio Console (**Messaging > Settings > WhatsApp sandbox settings**):
   - Set **When a message comes in** to `https://<your-ngrok-domain>/twilio/webhook` (method `POST`).
6. **Testing from different numbers / locations**:
   - You and your senior (from any country/number) just send `join <your-sandbox-word>` to `+1 415 523 8886` on WhatsApp, then start asking ALS/MND questions.

## Option 2: Run as a Meta WhatsApp Cloud API Agent

1. Install dependencies (`uv sync`) and set the WhatsApp variables in `.env` (see `.env.example`):
   - `WHATSAPP_ACCESS_TOKEN`
   - `WHATSAPP_PHONE_NUMBER_ID`
   - `WHATSAPP_VERIFY_TOKEN`

2. Start the persistent FastAPI server (loads the embedding model once in memory):

```powershell
uvicorn conversation_service.whatsapp_webhook:app --host 0.0.0.0 --port 8000
```

3. Expose port `8000` over HTTPS using `ngrok` (or Cloudflare Tunnel):

```powershell
ngrok http 8000
```

4. In the Meta Developer Dashboard (**WhatsApp > Configuration**):
   - Set **Callback URL** to `https://<your-ngrok-domain>/webhook`
   - Set **Verify token** to your `WHATSAPP_VERIFY_TOKEN`
   - Subscribe to the **`messages`** webhook field.

5. **Testing from different numbers / locations**:
   - In **WhatsApp > API Setup**, add your own and your senior's phone numbers (from any country/location) to the **To** recipient list (up to 5 test numbers in development mode).
   - Each phone number automatically gets its own persistent `session_id` in SQLite.
