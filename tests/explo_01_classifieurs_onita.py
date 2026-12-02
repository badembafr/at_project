"""EXPLORATION 1 : les 7 classifieurs d'Onita, sur 3 jeux, avec 3 tailles d'entraînement.

Question : d'où viennent les chiffres très bas des tableaux 1 à 3 d'Onita
(IMDB ~0,53 ; Spam ~0,87 au mieux ; Amazon ~0,75) ?
Hypothèse : ils ont été obtenus avec très peu d'exemples d'entraînement.
"""

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import GaussianNB, MultinomialNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.svm import LinearSVC
from sklearn.tree import DecisionTreeClassifier
from sklearn.dummy import DummyClassifier

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "clean" / "src"))
from commun import JEUX, charger, decoupage, evaluer, sac_de_mots  # noqa: E402

SORTIE = Path(__file__).resolve().parent / "resultats"
N_REP = 5
TAILLES = [50, 500, "tout"]

MODELES = {
    "LogReg": lambda: LogisticRegression(max_iter=2000),
    "LinearSVC": lambda: LinearSVC(),
    "DecisionTree": lambda: DecisionTreeClassifier(random_state=0),
    "RandomForest": lambda: RandomForestClassifier(n_estimators=100, n_jobs=-1, random_state=0),
    "GaussianNB*": lambda: GaussianNB(),  # * : sur les 3 000 mots les plus fréquents (besoin d'une matrice dense)
    "MultinomialNB": lambda: MultinomialNB(),
    "MLP": lambda: MLPClassifier(hidden_layer_sizes=(50,), max_iter=200, random_state=0),
    "KNN": lambda: KNeighborsClassifier(),
    "Majoritaire": lambda: DummyClassifier(strategy="most_frequent"),
}

lignes = []
for jeu in JEUX:
    textes, y = charger(jeu)
    for rep in range(N_REP):
        d = decoupage(y, rep)
        X = sac_de_mots(textes, d).tocsr()
        idx_train = np.concatenate([d["initial"], d["reservoir"]])
        rng = np.random.default_rng(rep)
        top = np.asarray(X[idx_train].sum(axis=0)).ravel().argsort()[::-1][:3000]
        for taille in TAILLES:
            if taille == "tout":
                idx = idx_train
            else:  # sous-échantillon stratifié simple
                idx = np.concatenate([
                    rng.choice(idx_train[y[idx_train] == c],
                               max(2, round(taille * (y[idx_train] == c).mean())), replace=False)
                    for c in (0, 1)
                ])
            for nom, fab in MODELES.items():
                t = time.time()
                Xtr, Xte = X[idx], X[d["test"]]
                if nom.startswith("GaussianNB"):
                    Xtr, Xte = Xtr[:, top].toarray(), Xte[:, top].toarray()
                clf = fab().fit(Xtr, y[idx])
                m = evaluer(clf, Xte, y[d["test"]])
                lignes.append({"jeu": jeu, "rep": rep, "taille": str(taille), "modele": nom, **m,
                               "temps": time.time() - t})
        print(jeu, "rep", rep, "ok", flush=True)

df = pd.DataFrame(lignes)
df.to_csv(SORTIE / "explo_01_brut.csv", index=False)
res = df.groupby(["jeu", "taille", "modele"])[["accuracy", "f1"]].agg(["mean", "std"]).round(3)
res.to_csv(SORTIE / "explo_01_resume.csv")
pd.set_option("display.width", 200, "display.max_rows", 200)
print(res)
