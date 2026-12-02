"""Étape 1 : télécharger et préparer les trois jeux de données.

Sortie : data/<jeu>.csv avec deux colonnes, `text` et `label` (0 ou 1).
    - sms    : SMS Spam Collection (UCI), 5 574 SMS, label 1 = spam
    - imdb   : critiques de films (Maas et al., 2011), 5 000 tirées au hasard, label 1 = positif
    - amazon : avis Amazon Polarity (même source que le jeu Kaggle cité par Onita),
               5 000 tirés au hasard, label 1 = positif

Usage : python src/01_telecharger_donnees.py
"""

import io
import zipfile
from pathlib import Path

import pandas as pd
import requests

DATA = Path(__file__).resolve().parent.parent / "data"
RAW = DATA / "brut"
N_AVIS = 5000  # comme Onita : environ 5 000 documents par jeu
GRAINE = 0

URLS = {
    "sms": "https://archive.ics.uci.edu/static/public/228/sms+spam+collection.zip",
    "imdb": "https://huggingface.co/datasets/stanfordnlp/imdb/resolve/main/plain_text/train-00000-of-00001.parquet",
    "amazon": "https://huggingface.co/datasets/fancyzhx/amazon_polarity/resolve/main/amazon_polarity/test-00000-of-00001.parquet",
}


def telecharger(nom: str) -> Path:
    """Télécharge le fichier brut une seule fois (cache dans data/brut/)."""
    dest = RAW / nom / Path(URLS[nom]).name.replace("+", "_")
    if not dest.exists():
        dest.parent.mkdir(parents=True, exist_ok=True)
        print(f"  téléchargement de {nom}…")
        r = requests.get(URLS[nom], timeout=300)
        r.raise_for_status()
        dest.write_bytes(r.content)
    return dest


def preparer_sms() -> pd.DataFrame:
    with zipfile.ZipFile(telecharger("sms")) as z:
        brut = z.read("SMSSpamCollection").decode("utf-8")
    lignes = [l.split("\t", 1) for l in brut.splitlines() if "\t" in l]
    df = pd.DataFrame(lignes, columns=["classe", "text"])
    df["label"] = (df["classe"] == "spam").astype(int)
    return df[["text", "label"]]


def preparer_imdb() -> pd.DataFrame:
    df = pd.read_parquet(telecharger("imdb"))  # colonnes text, label (1 = positif)
    df["text"] = df["text"].str.replace("<br />", " ", regex=False)
    return df.sample(N_AVIS, random_state=GRAINE)[["text", "label"]]


def preparer_amazon() -> pd.DataFrame:
    df = pd.read_parquet(telecharger("amazon"))  # colonnes label, title, content
    df["text"] = df["title"] + ". " + df["content"]
    return df.sample(N_AVIS, random_state=GRAINE)[["text", "label"]]


if __name__ == "__main__":
    for nom, fonction in [("sms", preparer_sms), ("imdb", preparer_imdb), ("amazon", preparer_amazon)]:
        print(nom)
        df = fonction().dropna().reset_index(drop=True)  # Onita : suppression des valeurs manquantes
        df.to_csv(DATA / f"{nom}.csv", index=False)
        print(f"  {len(df)} documents, {df['label'].mean():.1%} de classe 1 -> data/{nom}.csv")
