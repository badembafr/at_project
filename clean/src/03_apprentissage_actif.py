"""Étape 3 : reproduire l'étape 2 d'Onita (figure 1) — hasard contre incertitude.

Pour chaque jeu et chaque découpage (10 répétitions), on part des MÊMES 50 exemples
annotés, puis chaque règle choisit `budget` exemples un par un dans le réservoir.
Après chaque ajout, le classifieur est réentraîné et évalué sur le jeu de test.

Mesures :
    - courbe d'apprentissage (accuracy et F1) : moyenne ± écart-type ;
    - aire sous la courbe (= moyenne de la courbe sur tout le budget), un nombre par course ;
    - test de Wilcoxon apparié (mêmes découpages pour les deux règles) sur ces aires.

Sorties (dans resultats/) :
    courbes_<modele>_<budget>.csv, stats_<modele>_<budget>.csv,
    figures/courbe_<jeu>_<modele>_<budget>.(pdf|png)

Usage :
    python src/03_apprentissage_actif.py                          # régression logistique, 300 ajouts
    python src/03_apprentissage_actif.py --modele random_forest --budget 50   # protocole d'Onita
"""

import argparse

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from joblib import Parallel, delayed  # noqa: E402
from scipy.stats import wilcoxon  # noqa: E402

from commun import (JEUX, NOMS_JEUX, NOMS_MODELES, RESULTATS, boucle_active, charger,  # noqa: E402
                    decoupage, evaluer, modele, sac_de_mots)

REGLES = ["hasard", "incertitude"]
COULEURS = {"incertitude": "#257de0", "hasard": "#f47230"}   # palette validée (daltonisme, contraste)
STYLES = {"incertitude": "-", "hasard": "--"}                # double codage : couleur + trait
GRIS, ENCRE, ENCRE2, GRILLE = "#666666", "#191919", "#666666", "#e7e7e7"


def une_course(jeu, rep, regle, nom_modele, budget):
    textes, y = charger(jeu)
    d = decoupage(y, rep)
    X = sac_de_mots(textes, d).tocsr()
    courbe = boucle_active(X, y, d, regle, nom_modele, budget, rep)
    return [{"jeu": jeu, "rep": rep, "regle": regle, **p} for p in courbe]


def references(jeu, rep, nom_modele):
    """Plafond (classifieur entraîné sur tout l'entraînement) et repère « classe majoritaire »."""
    textes, y = charger(jeu)
    d = decoupage(y, rep)
    X = sac_de_mots(textes, d).tocsr()
    idx = np.concatenate([d["initial"], d["reservoir"]])
    out = {"jeu": jeu, "rep": rep}
    for nom, cle in [(nom_modele, "plafond"), ("classe_majoritaire", "majoritaire")]:
        m = evaluer(modele(nom, rep).fit(X[idx], y[idx]), X[d["test"]], y[d["test"]])
        out.update({f"{cle}_accuracy": m["accuracy"], f"{cle}_f1": m["f1"]})
    return out


def statistiques(df):
    """Aire sous la courbe par course, puis test de Wilcoxon apparié incertitude vs hasard."""
    lignes = []
    for jeu, metrique in [(j, m) for j in df.jeu.unique() for m in ("accuracy", "f1")]:
        aire = df[df.jeu == jeu].groupby(["regle", "rep"])[metrique].mean().unstack("regle")
        diff = aire["incertitude"] - aire["hasard"]
        p = wilcoxon(aire["incertitude"], aire["hasard"]).pvalue
        lignes.append({"jeu": jeu, "metrique": metrique,
                       "aire_hasard": aire["hasard"].mean(), "aire_incertitude": aire["incertitude"].mean(),
                       "gain_moyen": diff.mean(), "courses_gagnees": f"{(diff > 0).sum()}/{len(diff)}",
                       "p_wilcoxon": p})
    return pd.DataFrame(lignes)


def tracer(df, refs, jeu, nom_modele, budget):
    sous, ref = df[df.jeu == jeu], refs[refs.jeu == jeu].mean(numeric_only=True)
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.7))
    for ax, metrique, titre in zip(axes, ["f1", "accuracy"], ["F1", "Accuracy"]):
        for regle in REGLES:
            s = sous[sous.regle == regle].groupby("n_annotes")[metrique]
            moy, ec = s.mean(), s.std()
            ax.fill_between(moy.index, moy - ec, moy + ec, color=COULEURS[regle], alpha=0.15, lw=0)
            ax.plot(moy.index, moy, STYLES[regle], color=COULEURS[regle], lw=2,
                    label=regle.capitalize())
        n_min, n_max = sous.n_annotes.min(), sous.n_annotes.max()
        ax.axhline(ref[f"plafond_{metrique}"], color=GRIS, lw=1.2, ls=":")
        ax.annotate(f"plafond : tout annoté ({ref[f'plafond_{metrique}']:.2f})",
                    (n_min, ref[f"plafond_{metrique}"]), xytext=(2, 4),
                    textcoords="offset points", ha="left", va="bottom", fontsize=9, color=ENCRE2)
        bas, haut = ax.get_ylim()
        if metrique == "accuracy" and jeu == "sms":
            ax.axhline(ref["majoritaire_accuracy"], color=GRIS, lw=1, ls="-.")
            ax.annotate(f"repère : toujours « normal » ({ref['majoritaire_accuracy']:.2f})",
                        (n_max, ref["majoritaire_accuracy"]), xytext=(0, -4),
                        textcoords="offset points", ha="right", va="top", fontsize=9, color=ENCRE2)
            bas = min(bas, ref["majoritaire_accuracy"])
        haut = max(haut, ref[f"plafond_{metrique}"])
        marge = 0.1 * (haut - bas)
        ax.set_ylim(max(bas - marge, -0.02), min(haut + marge, 1.02))  # place pour les étiquettes
        if metrique == "f1":
            titre = "F1 (classe spam)" if jeu == "sms" else "F1 (classe positive)"
        ax.set_title(titre, fontsize=12, color=ENCRE, loc="left")
        ax.set_xlabel("Nombre d'exemples annotés", fontsize=10, color=ENCRE2)
        ax.grid(axis="y", color=GRILLE, lw=0.8)
        ax.tick_params(colors=ENCRE2, labelsize=9)
        for cote in ("top", "right"):
            ax.spines[cote].set_visible(False)
        for cote in ("left", "bottom"):
            ax.spines[cote].set_color("#c2c2c2")
    poignees, etiquettes = axes[0].get_legend_handles_labels()
    fig.legend(poignees[::-1], etiquettes[::-1], frameon=False, fontsize=10, ncol=2,
               loc="upper right", bbox_to_anchor=(0.99, 1.0))
    fig.suptitle(f"{NOMS_JEUX[jeu]} — {NOMS_MODELES[nom_modele].lower()}, "
                 f"moyenne ± écart-type sur {sous.rep.nunique()} répétitions",
                 fontsize=11, color=ENCRE2, x=0.01, ha="left")
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(RESULTATS / "figures" / f"courbe_{jeu}_{nom_modele}_{budget}.{ext}", dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--modele", default="regression_logistique",
                    choices=["regression_logistique", "naive_bayes", "random_forest"])
    ap.add_argument("--budget", type=int, default=300, help="nombre d'exemples ajoutés un par un")
    ap.add_argument("--rep", type=int, default=10, help="nombre de découpages aléatoires")
    ap.add_argument("--jeux", nargs="+", default=JEUX, choices=JEUX)
    ap.add_argument("--figures-seulement", action="store_true",
                    help="redessiner les figures à partir des CSV déjà calculés")
    a = ap.parse_args()
    suffixe = f"{a.modele}_{a.budget}"

    if a.figures_seulement:
        df = pd.read_csv(RESULTATS / f"courbes_{suffixe}.csv")
        refs = pd.read_csv(RESULTATS / f"references_{suffixe}.csv")
        a.jeux = [j for j in a.jeux if j in set(df.jeu)]
    else:
        taches = [(j, r, g) for j in a.jeux for r in range(a.rep) for g in REGLES]
        res = Parallel(n_jobs=-1, verbose=2)(delayed(une_course)(*t, a.modele, a.budget) for t in taches)
        df = pd.DataFrame([p for course in res for p in course])
        refs = pd.DataFrame(Parallel(n_jobs=-1)(delayed(references)(j, r, a.modele)
                                                for j in a.jeux for r in range(a.rep)))
        df.to_csv(RESULTATS / f"courbes_{suffixe}.csv", index=False)
        refs.to_csv(RESULTATS / f"references_{suffixe}.csv", index=False)

    stats = statistiques(df)
    stats = stats.merge(refs.groupby("jeu").mean(numeric_only=True).drop(columns="rep"), on="jeu")
    stats.round(4).to_csv(RESULTATS / f"stats_{suffixe}.csv", index=False)
    for jeu in a.jeux:
        tracer(df, refs, jeu, a.modele, a.budget)

    pd.set_option("display.width", 200)
    print(stats[["jeu", "metrique", "aire_hasard", "aire_incertitude", "gain_moyen",
                 "courses_gagnees", "p_wilcoxon"]].round(4).to_string(index=False))
    # Quelques points clés de la courbe (moyenne sur les découpages)
    n0 = df.n_annotes.min()
    pts = sorted({n0, n0 + min(50, a.budget), n0 + a.budget})
    tab = df[df.n_annotes.isin(pts)].groupby(["jeu", "regle", "n_annotes"])[["accuracy", "f1"]].mean()
    print(tab.round(3).unstack("n_annotes").to_string())
