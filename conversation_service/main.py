from __future__ import annotations

import argparse
import json
import threading
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from .config import MODELS
from .pipeline import ConversationResult, ALSConversationService
from .embedding_provider import LazyHuggingFaceEmbeddings


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="ALS/MND conversational RAG service")
    parser.add_argument("--query", help="Ask one question and exit")
    parser.add_argument("--session", default=str(uuid.uuid4()), help="Persistent session identifier")
    parser.add_argument(
        "--download-model",
        action="store_true",
        help="Download and store the embedding model locally, then exit",
    )
    parser.add_argument(
        "--server",
        action="store_true",
        help="Run as a persistent HTTP server",
    )
    parser.add_argument("--host", default="127.0.0.1", help="HTTP server host")
    parser.add_argument("--port", type=int, default=8000, help="HTTP server port")
    parser.add_argument(
        "--preload-model",
        action="store_true",
        help="Load embedding weights when the server starts",
    )
    parser.add_argument(
        "--model",
        choices=[MODELS.primary, MODELS.fallback_1, MODELS.fallback_2],
        default=MODELS.primary,
        help="Preferred Groq model; lower fallbacks are tried automatically",
    )
    return parser.parse_args()


def print_result(result: ConversationResult) -> None:
    print(result.answer)
    if result.cache_hit:
        print("\nCache: semantic cache hit")
    elif result.model:
        print(f"\nModel: {result.model}")

    if result.sources:
        print("\nSources:")
        for source in result.sources:
            print(source)


def run_server(args: argparse.Namespace) -> None:
    service = ALSConversationService(selected_model=args.model)

    class Handler(BaseHTTPRequestHandler):
        def _json_response(self, status: int, payload: dict) -> None:
            body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:
            if self.path != "/health":
                self._json_response(404, {"error": "Not found"})
                return
            self._json_response(200, {
                "status": "ok",
                "embedding_model_loaded": service.embeddings.is_loaded,
            })

        def do_POST(self) -> None:
            if self.path != "/ask":
                self._json_response(404, {"error": "Not found"})
                return

            try:
                length = int(self.headers.get("Content-Length", "0"))
                payload = json.loads(self.rfile.read(length).decode("utf-8"))
                query = str(payload.get("query", "")).strip()
                session_id = str(payload.get("session_id", "default-session")).strip()
                selected_model = str(payload.get("model", args.model))

                if selected_model != args.model:
                    request_service = ALSConversationService(selected_model=selected_model)
                    if args.preload_model:
                        request_service.embeddings.preload()
                else:
                    request_service = service

                result = request_service.ask(session_id, query)
                self._json_response(200, {
                    "answer": result.answer,
                    "sources": result.sources,
                    "model": result.model,
                    "cache_hit": result.cache_hit,
                })
            except Exception as error:
                self._json_response(500, {"error": str(error)})

        def log_message(self, format: str, *args) -> None:
            return

    server = ThreadingHTTPServer((args.host, args.port), Handler)

    if args.preload_model:
        def preload_in_background() -> None:
            service.embeddings.preload()
            print("Embedding model loaded in memory.", flush=True)

        threading.Thread(target=preload_in_background, daemon=True).start()

    print(f"ALS/MND service running at http://{args.host}:{args.port}", flush=True)
    server.serve_forever()


def main() -> None:
    args = parse_args()

    if args.download_model:
        provider = LazyHuggingFaceEmbeddings()
        local_path = provider.download()
        print(f"Embedding model stored at: {local_path}")
        return

    if args.server:
        run_server(args)
        return

    service = ALSConversationService(selected_model=args.model)
    if args.preload_model:
        service.embeddings.preload()
        print("Embedding model loaded in memory.")

    if args.query:
        print_result(service.ask(args.session, args.query))
        return

    print(
        "ALS/MND conversational RAG. "
        "Type 'exit' or 'quit' to stop."
    )
    while True:
        user_input = input("\nQuestion: ").strip()
        if user_input.lower() in {"exit", "quit"}:
            break
        if not user_input:
            continue
        print_result(service.ask(args.session, user_input))


if __name__ == "__main__":
    main()
