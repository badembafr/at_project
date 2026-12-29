"""Étape 7 : utiliser le transfert pour entraîner le modèle, et non pour choisir les textes.

Protocole fixé avant de voir les résultats :
    - Sentence-BERT, régression logistique à classes pondérées ;
    - source : les 5 000 textes étiquetés de l'AUTRE domaine (IMDB <-> Amazon) ;
    - deux façons d'apprendre : « cible seule » ou « source + cible » ;
    - deux règles de sélection : hasard ou incertitude ;
    - les 20 mêmes découpages, de 50 à 350 annotations ;
    - mesure principale : aire sous la courbe en accuracy, test de Wilcoxon et correction de Holm.
Règle de décision : l'amélioration est retenue si « source + cible » bat « cible seule », avec la
même règle de sélection (p corrigé < 0,05), sur les DEUX jeux.

Pondération : avec n exemples cibles annotés, la source et la cible pèsent chacune n/2 au total
(les 5 000 textes source ne noient donc pas les 50 premiers exemples). Le poids total reste n,
comme pour « cible seule » : la régularisation est la même. Dans chaque domaine, les deux
classes pèsent autant.

Repère « transfert direct » : la même régression logistique apprise sur la source seule, sans
aucune annotation cible.

Limite : les 20 découpages ont déjà servi aux étapes précédentes, ce test reste exploratoire.

Usage (après les scripts 01, 04 et 06) :
    python src/07_source_et_cible.py
    python src/07_source_et_cible.py --rep 2 --budget 20     # essai rapide
"""

import argparse

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from joblib import Parallel, delayed  # noqa: E402
from scipy.stats import wilcoxon  # noqa: E402

from commun import (NOMS_JEUX, RESULTATS, VecteursSbert, boucle_active, charger, decoupage,  # noqa: E402
                    evaluer, modele, sac_de_mots)

AUTRE = {"imdb": "amazon", "amazon": "imdb"}
MODELE = "regression_logistique"
REGLES = ["hasard", "incertitude"]
NOMS_METHODES = {"cible": "Cible seule", "source_cible": "Source + cible"}
COULEURS = {"hasard": "#f47230", "incertitude": "#257de0"}
STYLES = {"cible": "--", "source_cible": "-"}
GRIS, ENCRE, ENCRE2, GRILLE = "#666666", "#191919", "#666666", "#e7e7e7"


def poids(y_source: np.ndarray, y_cible: np.ndarray) -> np.ndarray:
    """Poids des exemples (source puis cible) : n/2 par domaine, n/4 par classe et par domaine."""
    n = len(y_cible)
    return np.concatenate([(n / 4) / np.bincount(y, minlength=2)[y] for y in (y_source, y_cible)])


def boucle_source_cible(X, y, d, Xs, ys, regle, budget, graine):
    """Même boucle que commun.boucle_active, mais le modèle apprend aussi sur la source.

    Les tirages aléatoires sont les mêmes : avec « hasard », les deux méthodes annotent
    exactement les mêmes textes cibles.
    """
    rng = np.random.default_rng(graine)
    annotes = list(d["initial"])
    reservoir = d["reservoir"].copy()
    courbe = []
    for t in range(budget + 1):
        clf = modele(MODELE, graine)
        clf.fit(np.vstack([Xs, X[annotes]]), np.concatenate([ys, y[annotes]]),
                sample_weight=poids(ys, y[annotes]))
        courbe.append({"n_annotes": len(annotes), **evaluer(clf, X[d["test"]], y[d["test"]])})
        if t == budget:
            break
        if regle == "hasard":
            k = rng.integers(len(reservoir))
        else:
            u = np.abs(clf.predict_proba(X[reservoir])[:, 1] - 0.5)
            k = rng.choice(np.flatnonzero(u == u.min()))
        annotes.append(reservoir[k])
        reservoir = np.delete(reservoir, k)
    return courbe


def un_decoupage(jeu, rep, budget):
    """Les quatre méthodes et le transfert direct sur un même découpage."""
    textes, y = charger(jeu)
    textes_s, ys = charger(f"{AUTRE[jeu]}_source")
    d = decoupage(y, rep)
    X = sac_de_mots(textes, d, "sbert")
    Xs = VecteursSbert().fit_transform(textes_s)   # même modèle figé pour la source
    lignes = []
    for regle in REGLES:
        courbes = {"cible": boucle_active(X, y, d, regle, MODELE, budget, rep, equilibre=True),
                   "source_cible": boucle_source_cible(X, y, d, Xs, ys, regle, budget, rep)}
        for methode, courbe in courbes.items():
            lignes += [{"jeu": jeu, "rep": rep, "methode": methode, "regle": regle, **p} for p in courbe]
    seul = modele(MODELE, rep, equilibre=True).fit(Xs, ys)
    transfert = {"jeu": jeu, "rep": rep, **evaluer(seul, X[d["test"]], y[d["test"]])}
    return lignes, transfert


def holm(p: np.ndarray) -> np.ndarray:
    ordre = np.argsort(p)
    ajuste = np.maximum.accumulate(p[ordre] * (len(p) - np.arange(len(p))))
    sortie = np.empty_like(ajuste)
    sortie[ordre] = np.minimum(ajuste, 1)
    return sortie


def statistiques(df):
    """« source + cible » contre « cible seule », à règle égale (2 comparaisons par jeu)."""
    blocs = []
    for jeu in AUTRE:
        for metrique in ("accuracy", "f1"):
            aire = df[df.jeu == jeu].groupby(["regle", "methode", "rep"])[metrique].mean()
            lignes = []
            for regle in REGLES:
                a, b = aire.loc[regle, "source_cible"], aire.loc[regle, "cible"]
                diff = a - b
                lignes.append({"jeu": jeu, "metrique": metrique, "regle": regle,
                               "aire_source_cible": a.mean(), "aire_cible": b.mean(),
                               "gain_moyen": diff.mean(), "ecart_type_gain": diff.std(),
                               "courses_gagnees": f"{(diff > 0).sum()}/{len(diff)}",
                               "p_wilcoxon": wilcoxon(diff).pvalue if diff.any() else 1.0})
            bloc = pd.DataFrame(lignes)
            bloc["p_holm"] = holm(bloc["p_wilcoxon"].to_numpy())
            blocs.append(bloc)
    return pd.concat(blocs, ignore_index=True)


def tracer(df, transfert, jeu, budget):
    sous = df[df.jeu == jeu]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2))
    for ax, metrique, titre in zip(axes, ["accuracy", "f1"], ["Accuracy", "F1 (classe positive)"]):
        for methode in NOMS_METHODES:
            for regle in REGLES:
                s = sous[(sous.methode == methode) & (sous.regle == regle)].groupby("n_annotes")[metrique]
                moy, ec = s.mean(), s.std()
                ax.fill_between(moy.index, moy - ec, moy + ec, color=COULEURS[regle], alpha=0.08, lw=0)
                ax.plot(moy.index, moy, ls=STYLES[methode], color=COULEURS[regle], lw=2,
                        label=f"{NOMS_METHODES[methode]}, {regle}")
        niveau = transfert[transfert.jeu == jeu][metrique].mean()
        ax.axhline(niveau, color=GRIS, lw=1.2, ls=":")
        ax.annotate(f"source seule, 0 annotation ({niveau:.2f})", (sous.n_annotes.min(), niveau),
                    xytext=(2, 4), textcoords="offset points", fontsize=9, color=ENCRE2, zorder=5,
                    bbox={"facecolor": "white", "alpha": 0.8, "edgecolor": "none", "pad": 1})
        ax.set_title(titre, fontsize=12, color=ENCRE, loc="left")
        ax.set_xlabel("Nombre d'exemples cibles annotés", fontsize=10, color=ENCRE2)
        ax.grid(axis="y", color=GRILLE, lw=0.8)
        ax.tick_params(colors=ENCRE2, labelsize=9)
        for cote in ("top", "right"):
            ax.spines[cote].set_visible(False)
        for cote in ("left", "bottom"):
            ax.spines[cote].set_color("#c2c2c2")
    fig.suptitle(f"{NOMS_JEUX[jeu]} (source : {NOMS_JEUX[AUTRE[jeu]]}) — Sentence-BERT, "
                 f"moyenne ± écart-type sur {sous.rep.nunique()} répétitions",
                 fontsize=11, color=ENCRE2, x=0.01, ha="left")
    fig.legend(*axes[0].get_legend_handles_labels(), frameon=False, fontsize=10, ncol=4,
               loc="lower center", handlelength=3)
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    for ext in ("pdf", "png"):
        fig.savefig(RESULTATS / "figures" / f"source_cible_{jeu}_{budget}.{ext}", dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--budget", type=int, default=300)
    ap.add_argument("--rep", type=int, default=20)
    a = ap.parse_args()

    taches = [(jeu, rep) for rep in range(a.rep) for jeu in AUTRE]
    sorties = Parallel(n_jobs=-1, return_as="generator")(
        delayed(un_decoupage)(jeu, rep, a.budget) for jeu, rep in taches)
    lignes, transferts = [], []
    for i, (courbes, transfert) in enumerate(sorties, 1):
        lignes += courbes
        transferts.append(transfert)
        print(f"  {i}/{len(taches)} terminé", flush=True)
    df, transfert = pd.DataFrame(lignes), pd.DataFrame(transferts)
    df.to_csv(RESULTATS / f"source_cible_courbes_{a.budget}.csv", index=False)
    transfert.to_csv(RESULTATS / f"source_cible_transfert_direct_{a.budget}.csv", index=False)
    stats = statistiques(df)
    stats.round(4).to_csv(RESULTATS / f"source_cible_stats_{a.budget}.csv", index=False)
    for jeu in AUTRE:
        tracer(df, transfert, jeu, a.budget)

    pd.set_option("display.width", 200, "display.max_columns", 20)
    for metrique in ("accuracy", "f1"):
        print(f"\nSource + cible contre cible seule (aire sous la courbe, {metrique})")
        print(stats[stats.metrique == metrique].drop(columns="metrique").round(4).to_string(index=False))

    print("\nSource seule, sans annotation cible")
    print(transfert.groupby("jeu")[["accuracy", "f1"]].mean().round(3).to_string())
    n0 = df.n_annotes.min()
    pts = sorted({n0, n0 + min(50, a.budget), n0 + a.budget})
    print("\nAccuracy moyenne selon le nombre d'exemples annotés")
    tab = df[df.n_annotes.isin(pts)].groupby(["jeu", "methode", "regle", "n_annotes"])["accuracy"].mean()
    print(tab.unstack("n_annotes").round(3).to_string())

    print("\nRègle de décision (accuracy, p corrigé < 0,05 sur les deux jeux)")
    for regle in REGLES:
        s = stats[(stats.metrique == "accuracy") & (stats.regle == regle)]
        retenue = ((s.gain_moyen > 0) & (s.p_holm < 0.05)).all()
        print(f"  sélection {regle} : amélioration {'RETENUE' if retenue else 'NON retenue'}")

    ancien = RESULTATS / f"at_courbes_sbert_{MODELE}_{a.budget}.csv"
    if ancien.exists():
        cles = ["jeu", "rep", "regle", "n_annotes"]
        m = df[df.methode == "cible"].merge(pd.read_csv(ancien), on=cles, suffixes=("", "_04"))
        print(f"\nContrôle : « cible seule » contre le script 04, {len(m)} points comparés, "
              f"écart maximal {(m.accuracy - m.accuracy_04).abs().max():.4f}")
