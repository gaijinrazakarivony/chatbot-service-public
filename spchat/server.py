"""Petit serveur web local (bibliothèque standard uniquement).

GET  /            interface de chat
GET  /api/info    informations sur l'index
POST /api/chat    {"question", "history", "audience"} -> flux NDJSON :
                  {"sources": [...]} puis {"delta": "..."} puis {"done": true}
"""
from __future__ import annotations

import json
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from . import config
from .ollama import OllamaError
from .rag import Bot

STATIC = Path(__file__).parent / "static"


def make_handler(bot: Bot):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):
            sys.stderr.write("%s\n" % (fmt % args))

        def _send(self, code: int, body: bytes, ctype: str):
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            if self.path in ("/", "/index.html"):
                self._send(200, (STATIC / "index.html").read_bytes(), "text/html; charset=utf-8")
            elif self.path == "/api/info":
                info = {**bot.index.meta, "chat_model": config.CHAT_MODEL,
                        "audiences": sorted({c["audience"] for c in bot.index.chunks})}
                self._send(200, json.dumps(info).encode(), "application/json")
            else:
                self._send(404, b"not found", "text/plain")

        def do_POST(self):
            if self.path != "/api/chat":
                return self._send(404, b"not found", "text/plain")
            try:
                n = int(self.headers.get("Content-Length") or 0)
                req = json.loads(self.rfile.read(n) or b"{}")
                question = str(req.get("question", "")).strip()[:4000]
                if not question:
                    return self._send(400, b"question vide", "text/plain")
            except (ValueError, json.JSONDecodeError):
                return self._send(400, b"JSON invalide", "text/plain")

            self.send_response(200)
            self.send_header("Content-Type", "application/x-ndjson; charset=utf-8")
            self.send_header("Cache-Control", "no-cache")
            self.end_headers()

            def emit(obj):
                self.wfile.write((json.dumps(obj, ensure_ascii=False) + "\n").encode())
                self.wfile.flush()

            try:
                hits, stream = bot.answer(question, req.get("history"), req.get("audience") or None)
                emit({"sources": [{k: h[k] for k in ("title", "url", "section", "audience", "score")}
                                  for h in hits]})
                for piece in stream:
                    emit({"delta": piece})
                emit({"done": True})
            except OllamaError as e:
                emit({"error": str(e)})
            except (BrokenPipeError, ConnectionResetError):
                pass

    return Handler


def serve(host: str = "127.0.0.1", port: int = 8000) -> None:
    bot = Bot()
    httpd = ThreadingHTTPServer((host, port), make_handler(bot))
    print(f"Chatbot prêt : http://{host}:{port}  (Ctrl+C pour arrêter)", file=sys.stderr)
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass
