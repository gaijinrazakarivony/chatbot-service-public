"""Point d'entrée :  python -m spchat <commande>"""
from __future__ import annotations

import argparse
import sys

from . import config


def main(argv=None):
    ap = argparse.ArgumentParser(prog="spchat", description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)

    d = sub.add_parser("download", help="télécharger les fiches (open data DILA)")
    d.add_argument("--audience", nargs="+", default=["part", "pro", "asso"],
                   choices=list(config.AUDIENCES))
    d.add_argument("--url", help="URL d'archive à utiliser à la place de l'URL par défaut")
    d.add_argument("--zip", help="archive zip déjà téléchargée à la main")

    i = sub.add_parser("index", help="découper et vectoriser les fiches")
    i.add_argument("--limit", type=int, help="n'indexer que N fiches (essai rapide)")
    i.add_argument("--batch-size", type=int, default=32)

    s = sub.add_parser("serve", help="lancer l'interface web locale")
    s.add_argument("--host", default="127.0.0.1")
    s.add_argument("--port", type=int, default=8000)

    sub.add_parser("chat", help="discuter dans le terminal")

    q = sub.add_parser("search", help="tester la recherche (sans LLM)")
    q.add_argument("query")

    a = ap.parse_args(argv)
    if a.cmd == "download":
        from .download import download
        download(a.audience, url=a.url, zip_file=a.zip)
    elif a.cmd == "index":
        from .index import build
        build(batch_size=a.batch_size, limit=a.limit)
    elif a.cmd == "serve":
        from .server import serve
        serve(a.host, a.port)
    elif a.cmd == "search":
        from .index import Index
        for h in Index().search(a.query):
            print(f"{h['score']:.3f}  {h['title']}  [{h['section']}]\n        {h['url']}")
    elif a.cmd == "chat":
        from .ollama import OllamaError
        from .rag import Bot
        bot, history = Bot(), []
        print("Posez votre question (Ctrl+D pour quitter).")
        while True:
            try:
                question = input("\n> ").strip()
            except (EOFError, KeyboardInterrupt):
                print()
                return
            if not question:
                continue
            try:
                hits, stream = bot.answer(question, history)
                reply = ""
                for piece in stream:
                    reply += piece
                    print(piece, end="", flush=True)
            except OllamaError as e:
                print(f"Erreur : {e}", file=sys.stderr)
                continue
            print("\n\nSources :")
            for n, h in enumerate(hits, 1):
                print(f"  [{n}] {h['title']} — {h['url']}")
            history += [{"role": "user", "content": question},
                        {"role": "assistant", "content": reply}]


if __name__ == "__main__":
    main()
