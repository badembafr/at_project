"""Étape 6 : un vecteur Sentence-BERT par texte, calculé une seule fois (hypothèse H2).

Le modèle est pré-entraîné et figé : il n'est jamais réentraîné sur nos données, et il ne voit
aucune étiquette. On encode les textes cibles (data/<jeu>.csv) et les textes source du comité
(data/<jeu>_source.csv), d'où quatre fichiers data/vecteurs/<nom>.npz.

Modèle par défaut : all-MiniLM-L6-v2, 384 dimensions, assez léger pour un processeur. Il ne lit que
les 256 premiers « tokens » d'un texte : la fin des longs avis est ignorée. Le script affiche la part
de textes concernés, à citer dans le rapport.

Usage (après les scripts 01 et 04) :
    python src/06_calculer_vecteurs.py
    python src/06_calculer_vecteurs.py --recommencer    # tout recalculer
"""

import argparse
import time

import numpy as np

from commun import DATA, charger, cles

NOMS = ["imdb", "imdb_source", "amazon", "amazon_source"]

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--encodeur", default="sentence-transformers/all-MiniLM-L6-v2")
    ap.add_argument("--recommencer", action="store_true", help="recalculer les vecteurs existants")
    a = ap.parse_args()

    manquants = [n for n in NOMS if not (DATA / f"{n}.csv").exists()]
    if manquants:
        ap.error(f"textes absents : {manquants}. Lancer d'abord les scripts 01 puis 04.")

    from sentence_transformers import SentenceTransformer   # import lent, donc fait ici

    dossier = DATA / "vecteurs"
    dossier.mkdir(exist_ok=True)
    encodeur = SentenceTransformer(a.encodeur)
    print(f"{a.encodeur} : {encodeur.max_seq_length} tokens lus au maximum, sur {encodeur.device}")

    for nom in NOMS:
        dest = dossier / f"{nom}.npz"
        textes, _ = charger(nom)
        empreintes = cles(textes)
        if dest.exists() and not a.recommencer:
            ancien = np.load(dest)
            if str(ancien["encodeur"]) == a.encodeur and np.array_equal(ancien["cles"], empreintes):
                print(f"{nom} : déjà calculé")
                continue
        debut = time.time()
        vecteurs = encodeur.encode([str(t) for t in textes], batch_size=32, normalize_embeddings=True,
                                   show_progress_bar=True)
        longueurs = [len(ids) for ids in encodeur.tokenizer([str(t) for t in textes], truncation=False,
                                                            padding=False, verbose=False)["input_ids"]]
        coupes = np.mean(np.array(longueurs) > encodeur.max_seq_length)
        provisoire = dest.with_suffix(".tmp")   # renommé à la fin : jamais de fichier incomplet
        with open(provisoire, "wb") as f:
            np.savez_compressed(f, cles=empreintes, vecteurs=vecteurs, encodeur=a.encodeur,
                                part_textes_coupes=coupes)
        provisoire.replace(dest)
        print(f"{nom} : {vecteurs.shape[0]} vecteurs de {vecteurs.shape[1]} dimensions, "
              f"{coupes:.1%} de textes coupés, {(time.time() - debut) / 60:.1f} min")
