# Chatbot local sur service-public.gouv.fr

Un assistant qui répond à vos questions sur les droits et démarches administratives
en s'appuyant sur les fiches pratiques de [service-public.gouv.fr](https://www.service-public.gouv.fr/),
**entièrement en local** : après le téléchargement initial, plus rien ne sort de votre machine.

Principe (RAG) :

1. **Téléchargement** des fiches au format XML depuis les flux open data officiels de la DILA
   (pas d'aspiration du site).
2. **Découpage** de chaque fiche en passages par section (situation, chapitre, cas…),
   puis **vectorisation** avec un modèle d'embeddings local (Ollama, `bge-m3` par défaut, multilingue).
3. **Recherche** des passages les plus proches de la question (similarité cosinus, numpy).
4. **Réponse** générée par un LLM local (Ollama, `qwen2.5:7b` par défaut) à partir de ces
   seuls passages, avec les sources citées et des liens vers les fiches officielles.

## Prérequis

- Python 3.10 ou plus
- [Ollama](https://ollama.com/download) installé et lancé
- Environ 10 Go de disque (modèles + données) et idéalement 16 Go de RAM.
  Un GPU accélère beaucoup l'indexation, mais n'est pas obligatoire.

## Installation

```bash
git clone <ce dépôt> chatbot-service-public   # ou copiez le dossier
cd chatbot-service-public
python -m venv .venv
source .venv/bin/activate          # Windows : .venv\Scripts\activate
pip install -r requirements.txt

ollama pull bge-m3                 # modèle d'embeddings (~1,2 Go)
ollama pull qwen2.5:7b             # modèle de dialogue (~4,7 Go)
```

## Utilisation

```bash
# 1. Télécharger les fiches (particuliers, professionnels, associations)
python -m spchat download
#    ou seulement les particuliers :  python -m spchat download --audience part

# 2. Construire l'index (essai rapide sur 50 fiches d'abord si vous voulez)
python -m spchat index --limit 50
python -m spchat index

# 3. Discuter
python -m spchat serve             # puis ouvrez http://127.0.0.1:8000
python -m spchat chat              # ou directement dans le terminal

# Tester la recherche seule, sans LLM
python -m spchat search "renouveler carte d'identité"
```

L'indexation complète (quelques milliers de fiches, quelques dizaines de milliers de passages)
prend de l'ordre de 10 à 30 min avec un GPU, et nettement plus sur CPU seul. Elle peut être
interrompue et relancée : les vecteurs déjà calculés sont gardés en cache.

### Mise à jour

Les fiches sont mises à jour régulièrement par la DILA. Pour rafraîchir :

```bash
python -m spchat download && python -m spchat index
```

Seuls les passages modifiés sont revectorisés.

### Si le téléchargement échoue

L'adresse des archives contient un numéro de version du schéma (`vdd/3.x/`) qui change
parfois. Vous pouvez :

- récupérer l'archive à la main sur [data.gouv.fr](https://www.data.gouv.fr/)
  (recherche « fiches pratiques service-public ») ou sur
  [lecomarquage.service-public.gouv.fr](https://lecomarquage.service-public.gouv.fr/), puis
  `python -m spchat download --zip vosdroits-latest.zip --audience part` ;
- ou donner l'URL directement : `python -m spchat download --audience part --url <URL>` ;
- ou changer les versions essayées : `SPCHAT_VDD_VERSIONS=3.5,3.4 python -m spchat download`.

## Réglages

Tout se règle par variables d'environnement :

| Variable | Défaut | Rôle |
|---|---|---|
| `OLLAMA_URL` | `http://localhost:11434` | adresse d'Ollama |
| `SPCHAT_CHAT_MODEL` | `qwen2.5:7b` | LLM de dialogue (ex. `mistral`, `llama3.1:8b`, `mistral-small` si vous avez la RAM) |
| `SPCHAT_EMBED_MODEL` | `bge-m3` | modèle d'embeddings (changer de modèle impose de réindexer) |
| `SPCHAT_TOP_K` | `6` | nombre de passages fournis au LLM |
| `SPCHAT_CHUNK_CHARS` | `1500` | taille max d'un passage (caractères) |
| `SPCHAT_DATA_DIR` | `data` | dossier des données et de l'index |

## Structure

```
spchat/
  download.py   téléchargement + extraction des archives DILA
  parse.py      XML des fiches -> sections de texte (titres, listes, tableaux, cas)
  index.py      découpage en passages, vectorisation, recherche
  ollama.py     client de l'API Ollama (embeddings + chat en streaming)
  rag.py        prompt et assemblage question + sources
  server.py     serveur web local (bibliothèque standard)
  static/       interface de chat
tests/          test de bout en bout avec un faux Ollama :  python -m unittest
```

Dépendances : `numpy` et `requests` uniquement.

## Limites

- Le modèle peut se tromper ou mal résumer : **vérifiez toujours sur la fiche officielle citée**,
  surtout pour les montants, délais et conditions. Ce n'est pas un conseil juridique.
- Les réponses reflètent l'état des fiches au moment du dernier téléchargement.
- Seules les fiches « Vos droits et démarches » sont indexées (pas les actualités, les
  simulateurs ni les téléservices).

## Licence du contenu

Les fiches pratiques de service-public.gouv.fr sont produites par la
**Direction de l'information légale et administrative (DILA)** et diffusées sous
[Licence Ouverte / Open Licence 2.0 (Etalab)](https://www.etalab.gouv.fr/licence-ouverte-open-licence/).
Vous pouvez les réutiliser librement, y compris commercialement, à condition de
mentionner la source et la date de dernière mise à jour, par exemple :
« Source : service-public.gouv.fr — DILA, données mises à jour le JJ/MM/AAAA ».
Ce projet n'est ni affilié à la DILA ni approuvé par elle.
