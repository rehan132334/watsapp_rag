from __future__ import annotations

import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

from conversation_service.config import MODELS
from conversation_service.observability import get_events
from conversation_service.pipeline import ALSConversationService


STATIC_DIR = Path(__file__).resolve().parent / "static"


class DashboardServer:
    def __init__(self, host: str = "127.0.0.1", port: int = 8010):
        self.host = host
        self.port = port
        self.service = ALSConversationService(selected_model=MODELS.primary)

    def run(self) -> None:
        service = self.service

        class Handler(BaseHTTPRequestHandler):
            def _json(self, status: int, payload: dict) -> None:
                body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Cache-Control", "no-store")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def _body(self) -> dict:
                length = int(self.headers.get("Content-Length", "0"))
                if not length:
                    return {}
                return json.loads(self.rfile.read(length).decode("utf-8"))

            def do_GET(self) -> None:
                parsed = urlparse(self.path)

                if parsed.path == "/api/events":
                    query = parse_qs(parsed.query)
                    limit = min(int(query.get("limit", [200])[0]), 1000)
                    session_id = query.get("session", [None])[0]
                    self._json(200, {"events": get_events(limit, session_id)})
                    return

                if parsed.path == "/api/summary":
                    events = get_events(1000)
                    stage_counts: dict[str, int] = {}
                    status_counts: dict[str, int] = {}
                    cache_hits = 0
                    pii_redactions = 0
                    guarded_blocks = 0

                    for event in events:
                        stage_counts[event["stage"]] = stage_counts.get(event["stage"], 0) + 1
                        status_counts[event["status"]] = status_counts.get(event["status"], 0) + 1
                        if event["stage"] == "semantic_cache" and event["status"] == "hit":
                            cache_hits += 1
                        if event["stage"] == "personal_information" and event["status"] == "redacted":
                            pii_redactions += 1
                        if event["status"] == "blocked":
                            guarded_blocks += 1

                    self._json(200, {
                        "events": len(events),
                        "cache_hits": cache_hits,
                        "pii_redactions": pii_redactions,
                        "guarded_blocks": guarded_blocks,
                        "stage_counts": stage_counts,
                        "status_counts": status_counts,
                    })
                    return

                if parsed.path == "/api/sessions":
                    events = get_events(1000)
                    sessions = sorted({event["session_id"] for event in events})
                    self._json(200, {"sessions": sessions})
                    return

                if parsed.path == "/api/health":
                    self._json(200, {
                        "status": "ok",
                        "embedding_model_loaded": service.embeddings.is_loaded,
                        "models": {
                            "primary": MODELS.primary,
                            "fallback_1": MODELS.fallback_1,
                            "fallback_2": MODELS.fallback_2,
                        },
                    })
                    return

                relative = parsed.path.lstrip("/") or "index.html"
                file_path = (STATIC_DIR / relative).resolve()
                if STATIC_DIR.resolve() not in file_path.parents:
                    self.send_error(403)
                    return
                if not file_path.is_file():
                    self.send_error(404)
                    return

                content_types = {
                    ".html": "text/html; charset=utf-8",
                    ".css": "text/css; charset=utf-8",
                    ".js": "text/javascript; charset=utf-8",
                }
                self.send_response(200)
                self.send_header("Content-Type", content_types.get(file_path.suffix, "application/octet-stream"))
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                self.wfile.write(file_path.read_bytes())

            def do_POST(self) -> None:
                if urlparse(self.path).path != "/api/chat":
                    self._json(404, {"error": "Not found"})
                    return

                try:
                    payload = self._body()
                    result = service.ask(
                        str(payload.get("session_id", "dashboard-session")),
                        str(payload.get("query", "")),
                    )
                    self._json(200, {
                        "answer": result.answer,
                        "sources": result.sources,
                        "model": result.model,
                        "cache_hit": result.cache_hit,
                    })
                except Exception as error:
                    self._json(500, {"error": str(error)})

            def log_message(self, format: str, *args) -> None:
                return

        server = ThreadingHTTPServer((self.host, self.port), Handler)
        print(f"Observability dashboard: http://{self.host}:{self.port}", flush=True)
        server.serve_forever()


if __name__ == "__main__":
    DashboardServer().run()
