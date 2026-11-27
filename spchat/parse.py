"""Lecture des fiches XML DILA et conversion en sections de texte.

Le schéma « vosdroits » utilise notamment : Publication (racine, attribut ID),
dc:title, dc:description, Introduction, Texte, Chapitre, SousChapitre, Titre,
Paragraphe, Liste/Item, Tableau/Rangee/Cellule, ListeSituations/Situation,
BlocCas/Cas, ServiceEnLigne, PourEnSavoirPlus, Reference, QuestionReponse...
Le parseur reste volontairement tolérant : toute balise inconnue est lue
comme du texte, pour survivre aux évolutions du schéma.
"""
from __future__ import annotations

import re
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from pathlib import Path

from . import config

# Blocs contenant un titre propre : ils ouvrent une nouvelle section.
SECTION_TAGS = {"Chapitre", "SousChapitre", "Situation", "Cas"}
# Métadonnées / navigation, sans intérêt pour répondre aux questions.
SKIP_TAGS = {
    "FilDAriane", "Theme", "SousThemePere", "DossierPere", "SousDossierPere",
    "Fiche", "Dossier", "SousDossier", "Audience", "Canal", "Partenaire",
    "Abreviation", "Definition", "ServiceEnLigne", "PourEnSavoirPlus",
    "Reference", "QuestionReponse", "CommentFaireSi", "InformationComplementaire",
    "Actualite", "VoirAussi", "OuSAdresser", "LienWeb", "Image",
    "Title", "Description", "Subject", "Creator", "Publisher", "Contributor",
    "Date", "Type", "Format", "Identifier", "Source", "Language", "Relation",
    "Coverage", "Rights", "SurTitre", "Sujet", "Pivot", "Lien",
}
CALLOUT = {"ANoter": "À noter", "ASavoir": "À savoir", "Attention": "Attention",
           "Rappel": "Rappel", "Exemple": "Exemple"}


def local(tag: str) -> str:
    return tag.rsplit("}", 1)[-1] if isinstance(tag, str) else ""


def _clean(s: str) -> str:
    s = re.sub(r"[ \t\r\f\v]+", " ", s)
    s = re.sub(r" *\n *", "\n", s)
    return re.sub(r"\n{3,}", "\n\n", s).strip()


def inline_text(el: ET.Element) -> str:
    """Texte d'un élément, en ignorant les sous-blocs de métadonnées."""
    parts = [el.text or ""]
    for c in el:
        if local(c.tag) not in SKIP_TAGS:
            parts.append(inline_text(c))
        parts.append(c.tail or "")
    return re.sub(r"\s+", " ", "".join(parts)).strip()


@dataclass
class Section:
    path: list[str]
    text: str


@dataclass
class Doc:
    id: str
    title: str
    url: str
    audience: str
    description: str = ""
    breadcrumb: list[str] = field(default_factory=list)
    date: str = ""
    sections: list[Section] = field(default_factory=list)


def _title_of(el: ET.Element) -> str:
    for c in el:
        if local(c.tag) == "Titre":
            return inline_text(c)
    return ""


def _walk(el: ET.Element, path: list[str], out: list[Section], buf: list[str]) -> None:
    for c in el:
        tag = local(c.tag)
        if tag in SKIP_TAGS:
            continue
        if tag in SECTION_TAGS:
            if buf:
                out.append(Section(list(path), _clean("\n".join(buf))))
                buf.clear()
            sub: list[str] = []
            _walk(c, path + [_title_of(c) or tag], out, sub)
            if sub:
                out.append(Section(path + [_title_of(c) or tag], _clean("\n".join(sub))))
            continue
        if tag == "Titre" and local(el.tag) in SECTION_TAGS:
            continue  # déjà utilisé comme intitulé de section
        if tag == "Tableau":
            for row in c.iter():
                if local(row.tag) in {"Rangee", "Rangée"}:
                    cells = [inline_text(x) for x in row if local(x.tag) == "Cellule"]
                    buf.append(" | ".join(cells))
            continue
        if tag == "Item":
            buf.append("- " + inline_text(c))
            continue
        if tag == "Paragraphe":
            t = inline_text(c)
            if t:
                buf.append(t)
            continue
        if tag in CALLOUT:
            inner: list[str] = []
            _walk(c, path, out, inner)
            if inner:
                buf.append(f"{CALLOUT[tag]} : " + " ".join(inner))
            continue
        # balise structurelle (Texte, Liste, ListeSituations, BlocCas, ...)
        _walk(c, path, out, buf)


def parse_file(p: Path, audience: str) -> Doc | None:
    try:
        root = ET.parse(p).getroot()
    except ET.ParseError:
        return None
    if local(root.tag) != "Publication":
        return None
    pid = root.get("ID") or p.stem
    # On garde les fiches (F...) et les ressources (R...) ; les pages N... sont
    # des pages de navigation (thèmes, dossiers) sans contenu propre.
    if pid.startswith("N"):
        return None

    def first(name: str) -> str:
        for c in root.iter():
            if local(c.tag) == name:
                return inline_text(c)
        return ""

    title = ""
    for c in root:
        if local(c.tag) == "title":
            title = inline_text(c)
    aud_slug = {"part": "particuliers", "pro": "professionnels-entreprises",
                "asso": "associations"}.get(audience, "particuliers")
    url = root.get("spUrl") or f"https://www.service-public.gouv.fr/{aud_slug}/vosdroits/{pid}"
    doc = Doc(
        id=pid, title=title or pid, url=url,
        audience=config.AUDIENCES.get(audience, audience),
        description=next((inline_text(c) for c in root if local(c.tag) == "description"), ""),
        breadcrumb=[inline_text(n) for n in root.iter() if local(n.tag) == "Niveau"],
        date=next((inline_text(c) for c in root if local(c.tag) == "date"), ""),
    )
    for c in root:
        tag = local(c.tag)
        if tag == "Introduction":
            buf: list[str] = []
            _walk(c, [], doc.sections, buf)
            if buf:
                doc.sections.insert(0, Section(["Introduction"], _clean("\n".join(buf))))
        elif tag in {"Texte", "ListeSituations", "BlocCas"}:
            buf = []
            _walk(c, [], doc.sections, buf)
            if buf:
                doc.sections.append(Section([], _clean("\n".join(buf))))
    if not doc.sections and doc.description:
        doc.sections.append(Section([], doc.description))
    doc.sections = [s for s in doc.sections if s.text]
    return doc if doc.sections else None


def iter_docs():
    for aud_dir in sorted(config.RAW_DIR.iterdir()) if config.RAW_DIR.exists() else []:
        if not aud_dir.is_dir():
            continue
        for p in sorted(aud_dir.glob("*.xml")):
            d = parse_file(p, aud_dir.name)
            if d:
                yield d
