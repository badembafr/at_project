"""Étape 2 : reproduire l'étape 1 d'Onita (tableaux 1 à 3) — comparer les classifieurs.

Pour chaque jeu, on entraîne 3 classifieurs (+ un repère « toujours la classe
majoritaire ») dans deux situations :
    - « 50 ex. » : seulement les 50 exemples annotés du départ ;
    - « tout »   : tous les documents d'entraînement (environ 4 000).
Évaluation sur le jeu de test (20 %), moyenne ± écart-type sur 10 découpages.

Sorties : resultats/tableau_classifieurs.csv et resultats/tableau_classifieurs.md
Usage   : python src/02_comparer_classifieurs.py
"""

import numpy as np
import pandas as pd

from commun import JEUX, NOMS_JEUX, NOMS_MODELES, RESULTATS, charger, decoupage, evaluer, modele, sac_de_mots

N_REP = 10
MODELES = ["regression_logistique", "naive_bayes", "random_forest", "classe_majoritaire"]

# Accuracy publiée par Onita (tableaux 1 à 3). Elle utilise un Naive Bayes gaussien.
ONITA = {
    "sms": {"regression_logistique": 0.733, "naive_bayes": 0.664, "random_forest": 0.867},
    "imdb": {"regression_logistique": 0.532, "naive_bayes": 0.524, "random_forest": 0.536},
    "amazon": {"regression_logistique": 0.697, "naive_bayes": 0.693, "random_forest": 0.751},
}

lignes = []
for jeu in JEUX:
    textes, y = charger(jeu)
    for rep in range(N_REP):
        d = decoupage(y, rep)
        X = sac_de_mots(textes, d)
        for situation, idx in [("50 ex.", d["initial"]),
                               ("tout", np.concatenate([d["initial"], d["reservoir"]]))]:
            for nom in MODELES:
                clf = modele(nom, rep).fit(X[idx], y[idx])
                lignes.append({"jeu": jeu, "rep": rep, "situation": situation, "modele": nom,
                               **evaluer(clf, X[d["test"]], y[d["test"]])})
    print(f"{jeu} : ok")

df = pd.DataFrame(lignes)
res = df.groupby(["jeu", "modele", "situation"])[["accuracy", "f1"]].agg(["mean", "std"])
res.columns = ["acc_moy", "acc_std", "f1_moy", "f1_std"]
res = res.reset_index()
res["onita_acc"] = [ONITA[j].get(m, np.nan) for j, m in zip(res.jeu, res.modele)]
res.round(4).to_csv(RESULTATS / "tableau_classifieurs.csv", index=False)

# Tableau lisible : accuracy (et F1) moyenne ± écart-type, à côté de la valeur d'Onita
md = []
for jeu in JEUX:
    md += [f"\n### {NOMS_JEUX[jeu]}\n",
           "| Classifieur | Onita (accuracy) | Nous, 50 ex. | Nous, tout |",
           "|---|---|---|---|"]
    for nom in MODELES:
        r = res[(res.jeu == jeu) & (res.modele == nom)].set_index("situation")
        cel = {s: f"acc {r.loc[s, 'acc_moy']:.3f} ± {r.loc[s, 'acc_std']:.3f} · F1 {r.loc[s, 'f1_moy']:.3f}"
               for s in ("50 ex.", "tout")}
        onita = ONITA[jeu].get(nom)
        md.append(f"| {NOMS_MODELES[nom]} | {onita if onita else '—'} | {cel['50 ex.']} | {cel['tout']} |")
md.append("\nNaive Bayes : Onita utilise la version gaussienne, nous la version multinomiale "
          "(adaptée aux comptages de mots).")
(RESULTATS / "tableau_classifieurs.md").write_text("\n".join(md), encoding="utf-8")
print("\n".join(md))
