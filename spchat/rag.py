"""Assemblage question + passages retrouvés -> réponse du LLM local."""
from __future__ import annotations

from typing import Iterator

from . import config, ollama
from .index import Index

SYSTEM = """Tu es un assistant qui aide les usagers à comprendre leurs droits et démarches \
administratives en France. Tu réponds en français, de façon claire et concrète.

Règles :
- Appuie-toi UNIQUEMENT sur les extraits de fiches service-public.gouv.fr fournis ci-dessous.
- Cite tes sources avec leur numéro entre crochets, par exemple [1] ou [2][3].
- Si les extraits ne permettent pas de répondre, dis-le franchement et suggère de \
consulter service-public.gouv.fr ou un service compétent. N'invente rien \
(ni montant, ni délai, ni condition).
- Si la réponse dépend de la situation de la personne, présente les différents cas.
- Rappelle si utile que les informations datent de la dernière mise à jour de l'index."""


def format_context(hits: list[dict]) -> str:
    blocks = []
    for n, h in enumerate(hits, 1):
        blocks.append(f"[{n}] {h['title']} ({h['audience']}) — {h['url']}\n{h['text']}")
    return "\n\n---\n\n".join(blocks)


class Bot:
    def __init__(self):
        self.index = Index()

    def answer(self, question: str, history: list[dict] | None = None,
               audience: str | None = None, model: str | None = None
               ) -> tuple[list[dict], Iterator[str]]:
        history = (history or [])[-6:]
        # Pour une question de relance (« et pour un mineur ? »), on enrichit
        # la recherche avec la question précédente de l'utilisateur.
        prev = [m["content"] for m in history if m.get("role") == "user"]
        query = f"{prev[-1]}\n{question}" if prev and len(question) < 80 else question
        hits = self.index.search(query, k=config.TOP_K, audience=audience)
        messages = [{"role": "system", "content": SYSTEM}]
        messages += [{"role": m["role"], "content": m["content"]} for m in history
                     if m.get("role") in {"user", "assistant"}]
        messages.append({"role": "user", "content":
                         f"Extraits de service-public.gouv.fr :\n\n{format_context(hits)}"
                         f"\n\n=====\nQuestion : {question}"})
        return hits, ollama.chat(messages, model=model)
