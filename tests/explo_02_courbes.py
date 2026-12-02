"""EXPLORATION 2 : hasard contre incertitude, sur les 3 jeux, plusieurs classifieurs et budgets.

Usage : python explo_02_courbes.py <modele> <budget> <n_rep> [jeux...]
  ex. : python explo_02_courbes.py regression_logistique 300 10
        python explo_02_courbes.py random_forest 50 10      (protocole d'Onita : 50 ajouts)
"""

import sys
from pathlib import Path

import pandas as pd
from joblib import Parallel, delayed

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "clean" / "src"))
from commun import JEUX, boucle_active, charger, decoupage, sac_de_mots  # noqa: E402

SORTIE = Path(__file__).resolve().parent / "resultats"
nom_modele, budget, n_rep = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
jeux = sys.argv[4:] or JEUX


def une_course(jeu, rep, regle):
    textes, y = charger(jeu)
    d = decoupage(y, rep)
    X = sac_de_mots(textes, d).tocsr()
    courbe = boucle_active(X, y, d, regle, nom_modele, budget, rep)
    return [{"jeu": jeu, "rep": rep, "regle": regle, **p} for p in courbe]


taches = [(j, r, g) for j in jeux for r in range(n_rep) for g in ("hasard", "incertitude")]
res = Parallel(n_jobs=-1, verbose=5)(delayed(une_course)(*t) for t in taches)
df = pd.DataFrame([p for course in res for p in course])
df.to_csv(SORTIE / f"explo_02_{nom_modele}_{budget}.csv", index=False)

# Résumé : accuracy et F1 au départ, à +50, à la fin ; aire sous la courbe (moyenne de la courbe)
for jeu in jeux:
    sous = df[df.jeu == jeu]
    n0 = sous.n_annotes.min()
    print(f"\n=== {jeu} ({nom_modele}, budget {budget}) ===")
    for regle in ("hasard", "incertitude"):
        s = sous[sous.regle == regle]
        par_n = s.groupby("n_annotes")[["accuracy", "f1"]].mean()
        aire = s.groupby("rep")[["accuracy", "f1"]].mean()
        pts = [n0, n0 + min(50, budget), n0 + budget]
        txt = "  ".join(f"n={n}: acc {par_n.loc[n, 'accuracy']:.3f} f1 {par_n.loc[n, 'f1']:.3f}" for n in pts)
        print(f"  {regle:12s} {txt}  | aire acc {aire.accuracy.mean():.3f}±{aire.accuracy.std():.3f}"
              f" f1 {aire.f1.mean():.3f}±{aire.f1.std():.3f}")
