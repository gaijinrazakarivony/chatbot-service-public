"""Client minimal pour l'API locale d'Ollama."""
from __future__ import annotations

import json
from typing import Iterator

import numpy as np
import requests

from . import config


class OllamaError(RuntimeError):
    pass


def _post(path: str, payload: dict, stream: bool = False):
    try:
        r = requests.post(f"{config.OLLAMA_URL}{path}", json=payload, stream=stream, timeout=600)
    except requests.ConnectionError as e:
        raise OllamaError(
            f"Ollama ne répond pas sur {config.OLLAMA_URL}. Lancez « ollama serve »."
        ) from e
    if r.status_code == 404 and "model" in r.text:
        raise OllamaError(f"Modèle absent : faites « ollama pull {payload.get('model')} ».")
    if r.status_code != 200:
        raise OllamaError(f"Ollama {r.status_code} : {r.text[:300]}")
    return r


def embed(texts: list[str], model: str | None = None) -> np.ndarray:
    r = _post("/api/embed", {"model": model or config.EMBED_MODEL, "input": texts})
    v = np.asarray(r.json()["embeddings"], dtype=np.float32)
    v /= np.linalg.norm(v, axis=1, keepdims=True) + 1e-12
    return v


def chat(messages: list[dict], model: str | None = None) -> Iterator[str]:
    r = _post("/api/chat", {"model": model or config.CHAT_MODEL, "messages": messages,
                            "stream": True, "options": {"temperature": 0.2}}, stream=True)
    for line in r.iter_lines():
        if not line:
            continue
        msg = json.loads(line)
        if "error" in msg:
            raise OllamaError(msg["error"])
        piece = msg.get("message", {}).get("content", "")
        if piece:
            yield piece
        if msg.get("done"):
            break
