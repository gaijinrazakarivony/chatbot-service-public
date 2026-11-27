"""Paramètres, surchargeables par variables d'environnement."""
import os
from pathlib import Path

DATA_DIR = Path(os.environ.get("SPCHAT_DATA_DIR", "data"))
RAW_DIR = DATA_DIR / "raw"          # archives zip et XML extraits
INDEX_DIR = DATA_DIR / "index"      # vecteurs + métadonnées

OLLAMA_URL = os.environ.get("OLLAMA_URL", "http://localhost:11434").rstrip("/")
EMBED_MODEL = os.environ.get("SPCHAT_EMBED_MODEL", "bge-m3")
CHAT_MODEL = os.environ.get("SPCHAT_CHAT_MODEL", "qwen2.5:7b")

CHUNK_CHARS = int(os.environ.get("SPCHAT_CHUNK_CHARS", "1500"))
CHUNK_OVERLAP = int(os.environ.get("SPCHAT_CHUNK_OVERLAP", "200"))
TOP_K = int(os.environ.get("SPCHAT_TOP_K", "6"))

# Flux officiels publiés par la DILA (« co-marquage » service-public.gouv.fr).
# Les mêmes fichiers sont référencés sur data.gouv.fr. La version du schéma
# (3.x) évolue de temps en temps : on essaie plusieurs versions dans l'ordre.
VDD_VERSIONS = os.environ.get("SPCHAT_VDD_VERSIONS", "3.4,3.3,3.2").split(",")
AUDIENCES = {
    "part": "Particuliers",
    "pro": "Professionnels",
    "asso": "Associations",
}
VDD_URL = "https://lecomarquage.service-public.gouv.fr/vdd/{version}/{audience}/zip/vosdroits-latest.zip"
USER_AGENT = "spchat/1.0 (chatbot local, usage personnel)"
