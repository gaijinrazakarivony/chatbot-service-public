"""Téléchargement des fiches pratiques depuis les flux open data de la DILA.

On n'aspire pas le site : la DILA publie l'intégralité des fiches
« Vos droits et démarches » sous forme d'archives XML (Licence Ouverte 2.0).
Un seul téléchargement par public (particuliers, pros, associations).
"""
from __future__ import annotations

import shutil
import sys
import zipfile
from pathlib import Path

import requests

from . import config


def _fetch(url: str, dest: Path) -> bool:
    headers = {"User-Agent": config.USER_AGENT}
    try:
        with requests.get(url, headers=headers, stream=True, timeout=60) as r:
            if r.status_code != 200:
                return False
            tmp = dest.with_suffix(".part")
            total = int(r.headers.get("content-length") or 0)
            done = 0
            with open(tmp, "wb") as f:
                for block in r.iter_content(1 << 20):
                    f.write(block)
                    done += len(block)
                    if total:
                        print(f"\r  {done * 100 // total:3d} %", end="", file=sys.stderr)
            print(file=sys.stderr)
            tmp.replace(dest)
            return True
    except requests.RequestException as e:
        print(f"  échec : {e}", file=sys.stderr)
        return False


def extract(zip_path: Path, audience: str) -> Path:
    out = config.RAW_DIR / audience
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)
    with zipfile.ZipFile(zip_path) as z:
        for info in z.infolist():
            name = Path(info.filename).name
            # On ne garde que les XML à plat ; on ignore tout chemin suspect.
            if info.is_dir() or not name.lower().endswith(".xml"):
                continue
            with z.open(info) as src, open(out / name, "wb") as dst:
                shutil.copyfileobj(src, dst)
    n = len(list(out.glob("*.xml")))
    print(f"  {n} fichiers XML extraits dans {out}", file=sys.stderr)
    return out


def download(audiences: list[str], url: str | None = None, zip_file: str | None = None) -> None:
    config.RAW_DIR.mkdir(parents=True, exist_ok=True)

    if zip_file:  # archive déjà téléchargée à la main
        extract(Path(zip_file), audiences[0])
        return

    for aud in audiences:
        dest = config.RAW_DIR / f"{aud}.zip"
        print(f"[{config.AUDIENCES.get(aud, aud)}]", file=sys.stderr)
        candidates = [url] if url else [
            config.VDD_URL.format(version=v.strip(), audience=aud) for v in config.VDD_VERSIONS
        ]
        for c in candidates:
            print(f"  téléchargement {c}", file=sys.stderr)
            if _fetch(c, dest):
                break
        else:
            sys.exit(
                "Impossible de télécharger l'archive. Récupérez-la à la main sur\n"
                "  https://www.data.gouv.fr (recherche « fiches pratiques service-public »)\n"
                "  ou https://lecomarquage.service-public.gouv.fr\n"
                "puis lancez :  python -m spchat download --zip chemin/vers/archive.zip "
                f"--audience {aud}"
            )
        extract(dest, aud)
