"""Découpage des fiches en passages et construction de l'index vectoriel local.

L'index tient dans deux fichiers :
  data/index/vectors.npy   matrice float16 (n_passages x dim), normalisée
  data/index/chunks.jsonl  un passage par ligne (texte + source)
La recherche se fait par produit scalaire (similarité cosinus) avec numpy :
pas de serveur de base vectorielle à installer, et c'est instantané pour
quelques dizaines de milliers de passages.
"""
from __future__ import annotations

import hashlib
import json
import sys
import time

import numpy as np

from . import config, ollama
from .parse import Doc, iter_docs


def split_text(text: str, size: int, overlap: int) -> list[str]:
    if len(text) <= size:
        return [text]
    paras = text.split("\n")
    out, cur = [], ""
    for p in paras:
        while len(p) > size:  # paragraphe très long : coupe dure sur un espace
            cut = p.rfind(" ", 0, size)
            cut = cut if cut > size // 2 else size
            if cur:
                out.append(cur)
                cur = ""
            out.append(p[:cut])
            p = p[max(0, cut - overlap):].lstrip()
        if cur and len(cur) + len(p) + 1 > size:
            out.append(cur)
            tail = cur[-overlap:]
            tail = tail[tail.find(" ") + 1:] if " " in tail else tail
            cur = tail + "\n" + p
        else:
            cur = f"{cur}\n{p}" if cur else p
    if cur:
        out.append(cur)
    return out


def chunk_doc(doc: Doc) -> list[dict]:
    chunks = []
    for s in doc.sections:
        heading = " > ".join(x for x in s.path if x)
        for i, piece in enumerate(split_text(s.text, config.CHUNK_CHARS, config.CHUNK_OVERLAP)):
            head = doc.title + (f" — {heading}" if heading else "")
            chunks.append({
                "doc_id": doc.id, "title": doc.title, "url": doc.url,
                "audience": doc.audience, "section": heading, "date": doc.date,
                # Le titre est répété dans le texte indexé : il porte souvent
                # l'essentiel du sens (« Carte d'identité : renouvellement »).
                "text": f"{head}\n{piece}",
            })
    return chunks


def build(batch_size: int = 32, limit: int | None = None) -> None:
    config.INDEX_DIR.mkdir(parents=True, exist_ok=True)
    chunks: list[dict] = []
    n_docs = 0
    for doc in iter_docs():
        chunks.extend(chunk_doc(doc))
        n_docs += 1
        if limit and n_docs >= limit:
            break
    if not chunks:
        sys.exit("Aucune fiche trouvée. Lancez d'abord :  python -m spchat download")
    print(f"{n_docs} fiches, {len(chunks)} passages à vectoriser avec {config.EMBED_MODEL}",
          file=sys.stderr)

    # Cache des vecteurs déjà calculés (réindexation après mise à jour des fiches).
    cache_path = config.INDEX_DIR / "cache.npz"
    cache: dict[str, np.ndarray] = {}
    if cache_path.exists():
        old = np.load(cache_path)
        cache = dict(zip(old["keys"].tolist(), old["vecs"]))
    keys = [hashlib.sha1(f"{config.EMBED_MODEL}\n{c['text']}".encode()).hexdigest() for c in chunks]
    todo = [i for i, k in enumerate(keys) if k not in cache]
    print(f"{len(chunks) - len(todo)} déjà en cache, {len(todo)} à calculer", file=sys.stderr)

    t0 = time.time()
    for b in range(0, len(todo), batch_size):
        ids = todo[b:b + batch_size]
        vecs = ollama.embed([chunks[i]["text"] for i in ids])
        for i, v in zip(ids, vecs):
            cache[keys[i]] = v.astype(np.float16)
        done = b + len(ids)
        rate = done / max(time.time() - t0, 1e-6)
        print(f"\r  {done}/{len(todo)}  ({rate:.0f} passages/s, "
              f"reste ~{(len(todo) - done) / max(rate, 1e-6) / 60:.0f} min)",
              end="", file=sys.stderr)
        if b and b % (batch_size * 50) == 0:  # sauvegarde régulière : reprise possible
            _save_cache(cache_path, cache)
    print(file=sys.stderr)
    _save_cache(cache_path, {k: cache[k] for k in keys})

    mat = np.stack([cache[k] for k in keys]).astype(np.float16)
    np.save(config.INDEX_DIR / "vectors.npy", mat)
    with open(config.INDEX_DIR / "chunks.jsonl", "w", encoding="utf-8") as f:
        for c in chunks:
            f.write(json.dumps(c, ensure_ascii=False) + "\n")
    (config.INDEX_DIR / "meta.json").write_text(json.dumps({
        "embed_model": config.EMBED_MODEL, "n_docs": n_docs, "n_chunks": len(chunks),
        "dim": int(mat.shape[1]), "built_at": time.strftime("%Y-%m-%d %H:%M"),
    }, indent=2))
    print(f"Index écrit dans {config.INDEX_DIR}", file=sys.stderr)


def _save_cache(path, cache):
    if cache:
        np.savez(path, keys=np.array(list(cache)), vecs=np.stack(list(cache.values())))


class Index:
    def __init__(self):
        meta_p = config.INDEX_DIR / "meta.json"
        if not meta_p.exists():
            raise FileNotFoundError("Index absent : lancez  python -m spchat index")
        self.meta = json.loads(meta_p.read_text())
        if self.meta["embed_model"] != config.EMBED_MODEL:
            print(f"Attention : l'index a été construit avec {self.meta['embed_model']}, "
                  f"pas {config.EMBED_MODEL}. Utilisation du modèle de l'index.", file=sys.stderr)
        self.model = self.meta["embed_model"]
        self.vecs = np.load(config.INDEX_DIR / "vectors.npy").astype(np.float32)
        with open(config.INDEX_DIR / "chunks.jsonl", encoding="utf-8") as f:
            self.chunks = [json.loads(line) for line in f]

    def search(self, query: str, k: int = config.TOP_K, audience: str | None = None) -> list[dict]:
        q = ollama.embed([query], model=self.model)[0]
        scores = self.vecs @ q
        if audience:
            mask = np.array([c["audience"] == audience for c in self.chunks])
            scores = np.where(mask, scores, -1.0)
        order = np.argsort(-scores)
        hits, per_doc = [], {}
        for i in order:
            c = self.chunks[int(i)]
            # au plus 2 passages par fiche, pour diversifier les sources
            if per_doc.get(c["doc_id"], 0) >= 2:
                continue
            per_doc[c["doc_id"]] = per_doc.get(c["doc_id"], 0) + 1
            hits.append({**c, "score": float(scores[i])})
            if len(hits) >= k:
                break
        return hits
