"""Faux serveur Ollama pour les tests (embeddings par sac de mots hachés)."""
import json, re, zlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import numpy as np

DIM = 256

def vec(t):
    v = np.zeros(DIM)
    for w in re.findall(r"\w+", t.lower()):
        v[zlib.crc32(w.encode()) % DIM] += 1
    return v.tolist()

class H(BaseHTTPRequestHandler):
    def log_message(self, *a): pass
    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        self.send_response(200); self.end_headers()
        if self.path == "/api/embed":
            self.wfile.write(json.dumps({"embeddings": [vec(t) for t in body["input"]]}).encode())
        else:
            ctx = body["messages"][-1]["content"]
            for w in ["D'après ", "les fiches ", "[1]."]:
                self.wfile.write((json.dumps({"message": {"content": w}, "done": False}) + "\n").encode())
            self.wfile.write((json.dumps({"message": {"content": ""}, "done": True, "ctx_len": len(ctx)}) + "\n").encode())

def start(port):
    s = ThreadingHTTPServer(("127.0.0.1", port), H)
    import threading; threading.Thread(target=s.serve_forever, daemon=True).start()
    return s
