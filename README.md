# ALS/MND Conversational RAG and WhatsApp Agent

A retrieval-augmented assistant for questions about Amyotrophic Lateral Sclerosis (ALS) and Motor Neuron Disease (MND). It can be used as an interactive command-line chat, a WhatsApp bot through Green-API, or a local web dashboard for inspecting pipeline activity.

> **Before you begin:** Python 3.13 or newer, API credentials for Groq and Pinecone, and a Pinecone index are required. Green-API and ngrok are additionally required for the WhatsApp demo.

## Step 1: Download the project

Open PowerShell (or a terminal with Git installed) and clone the repository:

```powershell
git clone https://github.com/rehan132334/watsapp_rag.git
cd watsapp_rag
```

Run the remaining setup commands from this `watsapp_rag` project directory.

## Architecture

```mermaid
flowchart TD
    CLI["CLI: conversation_service.main"] --> Pipeline["ALSConversationService.ask"]
    WA["Green-API / Twilio / Meta webhook"] --> Pipeline
    HTTP["Local /chat endpoint"] --> Pipeline
    Pipeline --> GuardIn["Input checks and PII redaction"]
    GuardIn --> Normalize["Query normalization and ALS/MND scoping"]
    Normalize --> Cache{"SQLite semantic cache"}
    Cache -- "hit (similarity >= 0.90)" --> GuardOut["Output checks and PII redaction"]
    Cache -- miss --> Embed["Local MiniLM ONNX embeddings"]
    Embed --> Dense["Pinecone dense search (up to 40 candidates)"]
    Dense --> BM25["BM25 + dense score fusion (0.35 / 0.65)"]
    BM25 --> Rerank["Pinecone reranker (up to 16 candidates)"]
    Rerank --> Gate{"Keep scores >= 0.15; up to 5"}
    Gate -- relevant documents --> Context["Add summary and last 5 messages"]
    Context --> Groq["Groq model gateway with retries and fallbacks"]
    Groq --> GuardOut
    Gate -- no relevant documents --> NoDocs["Return retrieval-safe response"]
    GuardOut --> Save["Write cache and conversation history"]
    Save --> Reply["Return answer and source citations"]
    NoDocs --> Reply
    Pipeline -. "stage events" .-> Events["SQLite observability events"]
    Events --> Dashboard["Dashboard on port 8010"]
```

### Request flow

1. The CLI, local HTTP endpoint, or a provider webhook passes a message and session ID to the shared `ALSConversationService` in `conversation_service/pipeline.py`.
2. Input guardrails check that the question is in scope, screen for prompt injection, and redact recognized personal information. Query normalization adds ALS/MND context where appropriate.
3. The service checks the SQLite semantic cache. Entries expire after two hours; sufficiently similar cached answers are output-checked and returned without retrieval or generation.
4. On a cache miss, the local `all-MiniLM-L6-v2` ONNX model embeds the query. Pinecone supplies up to 40 dense candidates; BM25 scores the candidate text and combines with dense scores at 0.35/0.65. Pinecone reranks up to 16 candidates, returning at most five documents that meet the 0.15 relevance threshold.
5. If no document passes the threshold, the service returns a response explaining it could not find supporting information. Otherwise, it sends the question, retrieved passages, session summary, and last five messages to Groq.
6. The model gateway tries the selected model and configured fallbacks, with up to three attempts per model. Output guardrails run before the answer is cached and added to conversation history. Conversation summaries are refreshed periodically.

### Main modules

| Module | Responsibility |
| --- | --- |
| `conversation_service/pipeline.py` | Coordinates validation, cache, retrieval, generation, memory, and event logging. |
| `conversation_service/whatsapp_webhook.py` | FastAPI app with `/greenapi/webhook`, `/twilio/webhook`, Meta `/webhook`, `/chat`, and `/health` routes. |
| `conversation_service/guardrails.py` | ALS/MND scope checks, prompt-guard classification, and input/output PII screening. |
| `conversation_service/retriever.py` | Pinecone vector search, BM25 score fusion, reranking, thresholding, and citation formatting. |
| `conversation_service/embedding_provider.py` | Downloads the MiniLM model on demand and uses its local ONNX model on CPU. |
| `conversation_service/cache.py` | SQLite semantic cache with a two-hour expiry and cosine-similarity threshold. |
| `conversation_service/memory.py` | SQLite conversation sessions, recent messages, and rolling summaries. |
| `conversation_service/model_gateway.py` | Groq chat requests, retries, and model fallback order. |
| `conversation_service/ingestion.py` | Reads PDFs from `documents/`, chunks them, embeds them, and upserts vectors to Pinecone. |
| `conversation_service/observability.py` and `observability_web/` | Persist pipeline events and serve a local monitoring dashboard. |

Conversation and cache data are stored under `conversation_service/data/`; observability events are stored in `conversation_service/data/observability.sqlite3`. These local files are not part of the source checkout.

## Step 2: Configure credentials and Pinecone

The project requires Python 3.13 or later (`.python-version` currently selects 3.13). Before running the assistant:

1. Create a Pinecone index named `watsapp-rag` (or set `PINECONE_INDEX` to another index name). The local embedding model produces 384-dimensional vectors, so the index must use that dimension. The ingestion command does not create the index.
2. Get a Groq API key and a Pinecone API key.
3. Obtain the project `.env` file directly from the project owner and place it in the repository root before running any commands. It must contain at least:

```dotenv
PINECONE_API_KEY=your_pinecone_api_key
GROQ_API_KEY=your_groq_api_key
```

The Pinecone index defaults to `watsapp-rag`. To use another index, add `PINECONE_INDEX=your-index-name`. For Green-API, also set the instance values shown in the Green-API console:

```dotenv
GREENAPI_API_URL=https://api.green-api.com
GREENAPI_ID_INSTANCE=your_id_instance
GREENAPI_API_TOKEN_INSTANCE=your_api_token_instance
```

Do not commit `.env` or share API tokens publicly. `.env` is ignored by Git; share it with collaborators privately and securely.

## Step 3: Install dependencies

Choose **one** installation method.

### Option A: uv

Install [uv](https://docs.astral.sh/uv/) if needed, then from the repository root:

```powershell
uv sync
```

To install the test dependency too:

```powershell
uv sync --extra test
```

Use `uv run` for the commands in the rest of this guide; it runs them in the project environment.

### Option B: pip

From the repository root, create and activate a virtual environment, then install the dependencies from `requirements.txt`:

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

If PowerShell prevents environment activation, call the virtual environment's Python directly instead, for example:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

On macOS/Linux, create and activate the environment with `python3.13 -m venv .venv` and `source .venv/bin/activate`, then use the same `python -m pip install` command.

## Step 4: Prepare the knowledge base

The PDFs in `documents/` must be indexed before document-backed answers can be returned. From the repository root, run:

```powershell
uv run python -m conversation_service.ingestion
```

Or, in the activated pip environment:

```powershell
python -m conversation_service.ingestion
```

This indexes every `documents/*.pdf` file into the configured Pinecone index. The default chunk size is 1200 characters with 250 characters of overlap. The command replaces existing vectors for each PDF by file name. It also clears the local semantic cache after a PDF is reindexed.

The MiniLM files are downloaded automatically on first use (including ingestion). To download them in advance:

```powershell
uv run python -m conversation_service.main --download-model
```

With pip, use `python -m conversation_service.main --download-model`.

## Step 5: Run from the CLI

Start interactive chat; type `exit` or `quit` to end the session:

```powershell
uv run python -m conversation_service.main --session demo
```

For pip, in the activated virtual environment:

```powershell
python -m conversation_service.main --session demo
```

Ask one question and exit:

```powershell
uv run python -m conversation_service.main --session demo --query "What are common early ALS symptoms?"
```

The CLI can also run its own small HTTP service, but this is separate from the FastAPI WhatsApp webhook:

```powershell
uv run python -m conversation_service.main --server --host 127.0.0.1 --port 8000
```

That optional service listens on port **8000**, with `GET /health` and `POST /ask`. The WhatsApp instructions below use the FastAPI app on **8001** instead.

## Step 6: Run the WhatsApp demo with Green-API

The FastAPI application runs on your computer. **ngrok** creates a public HTTPS tunnel to it so Green-API can deliver webhook events. Keep both the FastAPI terminal and the ngrok terminal open while testing.

### 1. Connect your Green-API instance

1. Create or open a Green-API instance and copy its instance ID and API token into the Green-API variables in `.env`.
2. In the Green-API console, connect your WhatsApp account by scanning the instance QR code and wait for the instance to become ready.
3. Configure the instance's incoming webhook URL. You will paste in the public URL from ngrok in step 3. Enable incoming message notifications (`incomingMessageReceived`); that is the event type this app processes.

### 2. Start the webhook app

In the first terminal, from the project root:

```powershell
uv run uvicorn conversation_service.whatsapp_webhook:app --host 127.0.0.1 --port 8001
```

With pip, use `python -m uvicorn conversation_service.whatsapp_webhook:app --host 127.0.0.1 --port 8001`.

#### Windows fallback when the virtual-environment executables are blocked

If Windows Application Control blocks `.venv\Scripts\python.exe` or `.venv\Scripts\uvicorn.exe`, run the installed system Python while adding the project's virtual-environment packages to `PYTHONPATH`. From the repository root in PowerShell:

```powershell
$env:PYTHONPATH = "C:\watsapp_rag\.venv\Lib\site-packages"
C:\Users\admin\AppData\Local\Microsoft\WindowsApps\PythonSoftwareFoundation.Python.3.13_qbz5n2kfra8p0\python.exe -m uvicorn conversation_service.whatsapp_webhook:app --host 127.0.0.1 --port 8001
```

The Python executable path above is specific to one Windows installation. If it does not exist on your machine, replace it with the path to your installed Python 3.13 executable. Keep the `.venv\Lib\site-packages` path aligned with the virtual environment where you installed this project's dependencies.

At startup the app checks its required Groq/Pinecone credentials and warms up the local embedding model. The first run may download the model. Check that the local app responds before configuring the provider:

```powershell
Invoke-RestMethod http://127.0.0.1:8001/health
```

### 3. Start the ngrok tunnel

Install ngrok and configure its auth token if prompted by ngrok. In a **second** terminal:

```powershell
ngrok http 127.0.0.1:8001
```

ngrok prints a public HTTPS forwarding address, for example `https://example.ngrok-free.app`. Keep the tunnel running, then set the Green-API webhook URL to:

```text
https://<your-ngrok-domain>/greenapi/webhook
```

Use the actual HTTPS hostname printed by ngrok, not the example above. If ngrok gives you a different URL after restarting, update the webhook setting in Green-API.

### 4. Send a WhatsApp message

Send a text message from the connected WhatsApp account to the bot's connected account. The webhook accepts private one-to-one messages; group chats and non-text messages are ignored or receive a request to send text. Green-API sends the event to `/greenapi/webhook`, the app queries the same RAG pipeline used by the CLI, and replies through the Green-API send-message endpoint.

Before using WhatsApp, you can test the same pipeline locally without a provider:

```powershell
$body = @{ session_id = "demo"; query = "What is ALS?" } | ConvertTo-Json
Invoke-RestMethod -Uri "http://127.0.0.1:8001/chat" -Method Post -ContentType "application/json" -Body $body
```

`GET /health` and `POST /chat` are local app endpoints. The Green-API callback is `POST /greenapi/webhook`.

### Ports at a glance

| Service | Default port | Start command |
| --- | ---: | --- |
| FastAPI WhatsApp webhook | 8001 in this guide | `uv run uvicorn conversation_service.whatsapp_webhook:app --host 127.0.0.1 --port 8001` |
| Optional CLI HTTP service | 8000 | `uv run python -m conversation_service.main --server` |
| Observability dashboard | 8010 | `uv run python -m observability_web.server` |
| ngrok | forwards a public URL to the selected local port | `ngrok http 8001` |

These are separate processes. The webhook and CLI HTTP service do not need to be running together. The observability dashboard is optional and can run alongside either one.

## Observability dashboard

In another terminal:

```powershell
uv run python -m observability_web.server
```

Open [http://127.0.0.1:8010](http://127.0.0.1:8010). For pip, run `python -m observability_web.server` in the activated environment. The dashboard displays request stages, cache outcomes, guardrail events, retrieval counts, model attempts, and sessions. Its test console calls the conversation pipeline directly.

## Tests

With uv:

```powershell
uv sync --extra test
uv run pytest
```

With pip, install pytest into the activated environment and run the suite:

```powershell
python -m pip install pytest
python -m pytest
```

## Project layout

```text
watsapp_rag/
├── conversation_service/       # RAG pipeline, providers, memory, CLI and webhooks
├── conversation_service/data/  # Runtime SQLite databases (created when running)
├── data_storing/                # Ingestion notebook
├── documents/                   # Source ALS/MND PDFs to ingest
├── observability_web/           # Local dashboard and static frontend
├── retrival/                    # Earlier standalone retrieval prototype
├── tests/                       # Pytest suite
├── pyproject.toml               # Project metadata and uv dependencies
└── requirements.txt             # pip runtime dependencies
```
