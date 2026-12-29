"""Étape 5 : pourquoi AT fait-il moins bien que le hasard ? Analyse des textes qu'il choisit.

Trois questions :
    1. Quels textes AT choisit-il ? On compare les `budget` textes au score AT le plus élevé à
       l'ensemble du jeu : le comité s'y trompe-t-il plus souvent ? hésite-t-il ? ses membres
       prédisent-ils des classes différentes, ou la même classe avec une confiance différente ?
    2. Quel membre du comité crée le désaccord ? (part de chacun dans le score AT, et taux d'erreur de
       chacun sur les textes choisis)
    3. Que devient le classifieur une fois ces textes annotés ? S'il prédit presque toujours la
       même classe, son accuracy tombe vers 0,5.

Les vraies étiquettes servent ici à comprendre le résultat, jamais à choisir les textes.
Deux protocoles : random forest et 50 ajouts (Onita), régression logistique et 300 ajouts (le nôtre).

Sorties (dans resultats/), avec <r> = comptages, tfidf ou sbert :
    analyse_at_textes_<r>.csv, analyse_at_modele_<r>.csv, figures/analyse_at_<r>.(pdf|png)

Usage (après le script 04, qui crée les textes source) :
    python src/05_analyser_choix_at.py
    python src/05_analyser_choix_at.py --representation tfidf
"""

import argparse
import importlib

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from joblib import Parallel, delayed  # noqa: E402

from commun import (NOMS_JEUX, REPRESENTATIONS, RESULTATS, charger, decoupage,  # noqa: E402
                    entrainer, evaluer, modele, sac_de_mots)

at = importlib.import_module("04_critere_at")   # comité, score AT, couleurs : mêmes définitions

PROTOCOLES = [("random_forest", 50), ("regression_logistique", 300)]
MEMBRES = ["regression_logistique", "naive_bayes", "svm"]


def parts_du_score(p1: np.ndarray) -> np.ndarray:
    """KL[p_moyen || p_m] de chaque membre m : tableau (membres, documents)."""
    p = np.clip(np.stack([1 - p1, p1], axis=-1), 1e-12, 1)
    moyenne = p.mean(axis=0)
    return (moyenne * np.log(moyenne / p)).sum(axis=-1)


def decrire(p1, y, longueur, qui) -> dict:
    """Résumé d'un groupe de textes `qui` (indices)."""
    p, vrai, moyenne = p1[:, qui], y[qui], p1[:, qui].mean(axis=0)
    votes = p > 0.5
    kl = parts_du_score(p).sum(axis=1)
    return {"textes": len(qui),
            "erreur_comite": np.mean((moyenne > 0.5) != vrai),
            "part_hesitation": np.mean(np.abs(moyenne - 0.5) < 0.1),   # p moyenne entre 0,4 et 0,6
            "part_votes_differents": np.mean(votes.any(axis=0) & ~votes.all(axis=0)),
            "part_positifs": vrai.mean(),
            "mots_median": np.median(longueur[qui]),
            **{f"part_score_{m}": v for m, v in zip(MEMBRES, kl / kl.sum())},
            **{f"erreur_{m}": np.mean(v != vrai) for m, v in zip(MEMBRES, votes)}}


def etat_du_modele(jeu, rep, representation, scores):
    """Classifieur entraîné en une fois sur les 50 exemples initiaux + les textes choisis."""
    textes, y = charger(jeu)
    d = decoupage(y, rep)
    X = sac_de_mots(textes, d, representation)
    lignes = []
    for nom, budget in PROTOCOLES:
        choix = {"hasard": np.random.default_rng(rep).permutation(d["reservoir"])[:budget]}
        for version, s in scores.items():
            choix[version] = d["reservoir"][np.argsort(-s[d["reservoir"]], kind="stable")[:budget]]
        for regle, ajoutes in choix.items():
            annotes = np.concatenate([d["initial"], ajoutes])
            clf = modele(nom, rep, equilibre=representation != "comptages")
            if nom == "random_forest":
                clf.set_params(n_jobs=1)
            entrainer(clf, X[annotes], y[annotes])
            predits = clf.predict(X[d["test"]]).mean()
            lignes.append({"modele": nom, "budget": budget, "jeu": jeu, "regle": regle, "rep": rep,
                           "part_positifs_annotes": y[annotes].mean(), "part_positifs_predits": predits,
                           "part_classe_dominante": max(predits, 1 - predits),
                           "accuracy": evaluer(clf, X[d["test"]], y[d["test"]])["accuracy"]})
    return lignes


def tracer(tranches, representation):
    """Taux d'erreur du comité par dixième de score AT (1 = accord, 10 = désaccord maximal)."""
    noms = {"at_meme": "Comité du même domaine", "at_autre": "Comité de l'autre domaine"}
    haut = max(60, 100 * tranches.erreur_comite.max() + 5)
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.9), sharey=True)
    for ax, jeu in zip(axes, at.AUTRE):
        for version in ("at_meme", "at_autre"):
            s = tranches[(tranches.jeu == jeu) & (tranches.comite == version)]
            ax.plot(s.dixieme, 100 * s.erreur_comite, color=at.COULEURS[version], lw=2, marker="o", ms=6,
                    ls=at.STYLES[version], label=noms[version])
        ax.axhline(50, color=at.GRIS, lw=1.2, ls=":")
        ax.annotate("pile ou face (50 %)", (1, 50), xytext=(0, 4), textcoords="offset points",
                    fontsize=9, color=at.ENCRE2)
        ax.set_ylim(-2, haut)
        ax.set_xticks(range(1, 11))
        ax.set_title(NOMS_JEUX[jeu], fontsize=12, color=at.ENCRE, loc="left")
        ax.set_xlabel("Dixième de score AT (10 = textes choisis en premier)", fontsize=10, color=at.ENCRE2)
        ax.grid(axis="y", color=at.GRILLE, lw=0.8)
        ax.tick_params(colors=at.ENCRE2, labelsize=9)
        for cote in ("top", "right"):
            ax.spines[cote].set_visible(False)
        for cote in ("left", "bottom"):
            ax.spines[cote].set_color("#c2c2c2")
    axes[0].set_ylabel("Erreur du comité (%)", fontsize=10, color=at.ENCRE2)
    fig.legend(*axes[0].get_legend_handles_labels(), frameon=False, fontsize=10, ncol=2,
               loc="lower center", handlelength=3.5)
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    for ext in ("pdf", "png"):
        fig.savefig(RESULTATS / "figures" / f"analyse_at_{representation}.{ext}", dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--representation", default="comptages", choices=list(REPRESENTATIONS))
    ap.add_argument("--rep", type=int, default=20, help="nombre de découpages")
    a = ap.parse_args()

    print("Entraînement des comités…")
    comites = {jeu: at.entrainer_comite(jeu, a.representation) for jeu in at.AUTRE}

    groupes, tranches, scores = [], [], {}
    for jeu in at.AUTRE:
        textes, y = charger(jeu)
        longueur = np.array([len(t.split()) for t in textes])
        scores[jeu] = {}
        for version, source in [("at_meme", jeu), ("at_autre", at.AUTRE[jeu])]:
            p1 = at.probas_comite(comites[source], textes)
            s = scores[jeu][version] = at.score_at(p1)
            ordre = np.argsort(-s, kind="stable")
            for nom, qui in [("tous", ordre), ("300 choisis", ordre[:300]), ("50 choisis", ordre[:50])]:
                groupes.append({"jeu": jeu, "comite": version, "groupe": nom,
                                **decrire(p1, y, longueur, qui)})
            for i, qui in enumerate(np.array_split(ordre[::-1], 10), 1):
                tranches.append({"jeu": jeu, "comite": version, "dixieme": i,
                                 "erreur_comite": np.mean((p1[:, qui].mean(axis=0) > 0.5) != y[qui])})
    groupes, tranches = pd.DataFrame(groupes), pd.DataFrame(tranches)
    groupes.round(4).to_csv(RESULTATS / f"analyse_at_textes_{a.representation}.csv", index=False)
    tracer(tranches, a.representation)

    print("Entraînement des classifieurs…")
    res = Parallel(n_jobs=-1)(delayed(etat_du_modele)(jeu, rep, a.representation, scores[jeu])
                              for jeu in at.AUTRE for rep in range(a.rep))
    etat = pd.DataFrame([ligne for bloc in res for ligne in bloc])
    etat.round(4).to_csv(RESULTATS / f"analyse_at_modele_{a.representation}.csv", index=False)

    pd.set_option("display.width", 200, "display.max_columns", 20)
    fixes = ["jeu", "comite", "groupe"]
    print("\n1. Quels textes AT choisit-il ?")
    print(groupes[fixes + ["erreur_comite", "part_hesitation", "part_votes_differents", "part_positifs",
                           "mots_median"]].round(3).to_string(index=False))
    print("\n2. Quel membre du comité crée le désaccord ? (part du score AT)")
    print(groupes[fixes + [f"part_score_{m}" for m in MEMBRES]].round(3).to_string(index=False))
    print("\nErreur de chaque membre")
    print(groupes[fixes + [f"erreur_{m}" for m in MEMBRES]].round(3).to_string(index=False))
    print("\nErreur du comité par dixième de score AT (10 = désaccord maximal)")
    print(tranches.pivot(index=["jeu", "comite"], columns="dixieme", values="erreur_comite").round(3).to_string())
    print("\n3. Que devient le classifieur ? (moyenne sur les découpages)")
    print(etat.groupby(["modele", "budget", "jeu", "regle"])[
        ["part_positifs_annotes", "part_positifs_predits", "part_classe_dominante", "accuracy"]
    ].mean().round(3).to_string())
