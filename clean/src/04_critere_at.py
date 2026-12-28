"""Étape 4 : le critère AT d'Onita, avec un comité du même domaine puis d'un autre domaine.

Quatre règles de sélection, sur les mêmes découpages :
    - hasard, incertitude   : comme dans le script 03 ;
    - AT, même domaine      : comité appris sur d'autres textes du MÊME jeu (situation d'Onita, H1) ;
    - AT, autre domaine     : comité appris sur l'AUTRE jeu d'avis (vrai transfert, H3).

Le comité = 3 classifieurs (régression logistique, Naive Bayes, SVM linéaire) entraînés une fois
sur 5 000 textes source, puis figés. Le score AT d'un texte est le désaccord du comité :
    AT(x) = (1/M) * somme_m KL[ p_moyen(.|x) || p_m(.|x) ]          (formule d'Onita)

Repère « transfert direct » : le comité source prédit lui-même les étiquettes du jeu de test,
sans AUCUNE annotation cible. Si la boucle ne le dépasse pas, annoter n'a servi à rien.

Pas de fuite de données : les textes source (data/<jeu>_source.csv) sont tirés parmi les
documents absents de data/<jeu>.csv, donc jamais présents dans le réservoir ni dans le test.

Statistiques : aire sous la courbe par découpage, test de Wilcoxon apparié pour chaque paire de
règles, puis correction de Holm (6 comparaisons par jeu et par mesure). Les découpages réutilisent
les mêmes 5 000 documents : ils ne sont pas indépendants, les p-valeurs sont donc indicatives.

Sorties (dans resultats/), avec <s> = <modele>_<budget> :
    at_courbes_<s>.csv, at_stats_<s>.csv, at_transfert_direct_<s>.csv, at_diagnostic_<s>.csv,
    figures/at_<jeu>_<s>.(pdf|png)

Usage (après le script 01) :
    python src/04_critere_at.py --rep 2 --budget 20                 # essai rapide
    python src/04_critere_at.py                                     # 20 découpages, 300 ajouts
    python src/04_critere_at.py --modele random_forest --budget 50  # protocole d'Onita
"""

import argparse
import importlib
from itertools import combinations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from joblib import Parallel, delayed  # noqa: E402
from scipy.stats import wilcoxon  # noqa: E402
from sklearn.calibration import CalibratedClassifierCV  # noqa: E402
from sklearn.feature_extraction.text import CountVectorizer  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.metrics import accuracy_score, f1_score  # noqa: E402
from sklearn.naive_bayes import MultinomialNB  # noqa: E402
from sklearn.svm import LinearSVC  # noqa: E402

from commun import (DATA, NOMS_JEUX, NOMS_MODELES, RESULTATS, boucle_active, charger,  # noqa: E402
                    decoupage, sac_de_mots)

AUTRE = {"imdb": "amazon", "amazon": "imdb"}   # chaque jeu d'avis sert de source à l'autre
N_SOURCE = 5000
GRAINE_SOURCE = 1

REGLES = ["hasard", "incertitude", "at_meme", "at_autre"]
NOMS_REGLES = {"hasard": "Hasard", "incertitude": "Incertitude",
               "at_meme": "AT, même domaine", "at_autre": "AT, autre domaine"}
COULEURS = {"hasard": "#f47230", "incertitude": "#257de0", "at_meme": "#1baf7a", "at_autre": "#a83279"}
STYLES = {"hasard": "--", "incertitude": "-", "at_meme": "-.", "at_autre": (0, (6, 1.5))}
GRIS, ENCRE, ENCRE2, GRILLE = "#666666", "#191919", "#666666", "#e7e7e7"


# ---------- Données source ----------

def normaliser(textes: pd.Series) -> pd.Series:
    """Texte sans différences d'espaces ni de casse, pour repérer les doublons."""
    return textes.str.split().str.join(" ").str.lower()


def preparer_source(jeu: str) -> None:
    """Crée data/<jeu>_source.csv : 5 000 textes du même jeu, tous absents de data/<jeu>.csv."""
    dest = DATA / f"{jeu}_source.csv"
    if dest.exists():
        return
    telecharger = importlib.import_module("01_telecharger_donnees").telecharger
    df = pd.read_parquet(telecharger(jeu))
    if jeu == "imdb":   # même préparation que dans le script 01
        df["text"] = df["text"].str.replace("<br />", " ", regex=False)
    else:
        df["text"] = df["title"] + ". " + df["content"]
    df = df[["text", "label"]].dropna()
    cle = normaliser(df["text"])
    cible = set(normaliser(pd.read_csv(DATA / f"{jeu}.csv")["text"]))
    df = df[~cle.isin(cible) & ~cle.duplicated()]
    df = df.sample(N_SOURCE, random_state=GRAINE_SOURCE).reset_index(drop=True)
    df.to_csv(dest, index=False)
    print(f"{dest.name} : {len(df)} textes, {df['label'].mean():.1%} de classe 1")


# ---------- Comité et critère AT ----------

def entrainer_comite(source: str):
    """Comité figé. Il garde SON vocabulaire (celui de la source), distinct de celui de la boucle.

    Naive Bayes et SVM sont calibrés : le SVM ne donne pas de probabilités, et celles de
    Naive Bayes, presque toujours proches de 0 ou 1, domineraient à elles seules le désaccord.
    """
    textes, y = charger(f"{source}_source")
    vect = CountVectorizer()
    X = vect.fit_transform(textes)
    membres = {
        "regression_logistique": LogisticRegression(max_iter=2000),
        "naive_bayes": CalibratedClassifierCV(MultinomialNB(), cv=5),
        "svm": CalibratedClassifierCV(LinearSVC(C=0.1, max_iter=10000, random_state=0), cv=5),
    }
    return vect, {nom: clf.fit(X, y) for nom, clf in membres.items()}


def probas_comite(comite, textes: np.ndarray) -> np.ndarray:
    """P(classe 1) prédite par chaque membre : tableau (membres, documents)."""
    vect, membres = comite
    X = vect.transform(textes)
    return np.array([clf.predict_proba(X)[:, 1] for clf in membres.values()])


def score_at(p1: np.ndarray) -> np.ndarray:
    """Critère AT : moyenne sur les membres de KL[p_moyen || p_m], un score par document."""
    p = np.clip(np.stack([1 - p1, p1], axis=-1), 1e-12, 1)   # (membres, documents, classes)
    moyenne = p.mean(axis=0)
    return (moyenne * np.log(moyenne / p)).sum(axis=-1).mean(axis=0)


# ---------- Expériences ----------

def un_decoupage(jeu, rep, nom_modele, budget, scores):
    """Les quatre règles sur un même découpage : elles partent des mêmes 50 exemples."""
    textes, y = charger(jeu)
    d = decoupage(y, rep)
    X = sac_de_mots(textes, d).tocsr()
    lignes = []
    for regle in REGLES:
        nom = "score_fixe" if regle in scores else regle
        courbe = boucle_active(X, y, d, nom, nom_modele, budget, rep, scores.get(regle))
        lignes += [{"jeu": jeu, "rep": rep, "regle": regle, **p} for p in courbe]
    return lignes


def transfert_direct(jeu, version, p1, n_rep):
    """Prédiction moyenne du comité sur chaque jeu de test, sans annotation cible."""
    _, y = charger(jeu)
    pred = (p1.mean(axis=0) > 0.5).astype(int)
    lignes = []
    for rep in range(n_rep):
        test = decoupage(y, rep)["test"]
        lignes.append({"jeu": jeu, "comite": version, "rep": rep,
                       "accuracy": accuracy_score(y[test], pred[test]),
                       "f1": f1_score(y[test], pred[test])})
    return lignes


def diagnostic(jeu, version, source, p1, scores, budget):
    """Que vaut le comité, et quels textes AT préfère-t-il ? (aide à interpréter les courbes)"""
    textes, y = charger(jeu)
    longueur = np.array([len(t.split()) for t in textes])
    choisis = np.argsort(-scores)[:budget]
    noms = ["regression_logistique", "naive_bayes", "svm"]
    return {"jeu": jeu, "comite": version, "source": source,
            **{f"acc_{n}": accuracy_score(y, p > 0.5) for n, p in zip(noms, p1)},
            "score_at_median": np.median(scores), "score_at_max": scores.max(),
            "part_positifs_tous": y.mean(), "part_positifs_choisis": y[choisis].mean(),
            "mots_median_tous": np.median(longueur), "mots_median_choisis": np.median(longueur[choisis])}


# ---------- Statistiques ----------

def holm(p: np.ndarray) -> np.ndarray:
    """Correction de Holm pour comparaisons multiples."""
    ordre = np.argsort(p)
    ajuste = np.maximum.accumulate(p[ordre] * (len(p) - np.arange(len(p))))
    sortie = np.empty_like(ajuste)
    sortie[ordre] = np.minimum(ajuste, 1)
    return sortie


def statistiques(df):
    """Compare les règles deux à deux ; gain_moyen > 0 signifie que regle_a fait mieux."""
    blocs = []
    for jeu in df.jeu.unique():
        for metrique in ("accuracy", "f1"):
            aire = df[df.jeu == jeu].groupby(["regle", "rep"])[metrique].mean().unstack("regle")
            lignes = []
            for b, a in combinations(REGLES, 2):
                diff = aire[a] - aire[b]
                lignes.append({"jeu": jeu, "metrique": metrique, "regle_a": a, "regle_b": b,
                               "aire_a": aire[a].mean(), "aire_b": aire[b].mean(),
                               "gain_moyen": diff.mean(), "ecart_type_gain": diff.std(),
                               "courses_gagnees": f"{(diff > 0).sum()}/{len(diff)}",
                               "p_wilcoxon": wilcoxon(diff).pvalue if diff.any() else 1.0})
            bloc = pd.DataFrame(lignes)
            bloc["p_holm"] = holm(bloc["p_wilcoxon"].to_numpy())
            blocs.append(bloc)
    return pd.concat(blocs, ignore_index=True)


# ---------- Figure ----------

def tracer(df, direct, jeu, nom_modele, budget):
    sous = df[df.jeu == jeu]
    repere = direct[(direct.jeu == jeu) & (direct.comite == "at_autre")]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2))
    for ax, metrique, titre in zip(axes, ["accuracy", "f1"], ["Accuracy", "F1 (classe positive)"]):
        for regle in REGLES:
            s = sous[sous.regle == regle].groupby("n_annotes")[metrique]
            moy, ec = s.mean(), s.std()
            ax.fill_between(moy.index, moy - ec, moy + ec, color=COULEURS[regle], alpha=0.10, lw=0)
            ax.plot(moy.index, moy, ls=STYLES[regle], color=COULEURS[regle], lw=2, label=NOMS_REGLES[regle])
        niveau = repere[metrique].mean()
        ax.axhline(niveau, color=GRIS, lw=1.2, ls=":")
        ax.annotate(f"transfert direct depuis {NOMS_JEUX[AUTRE[jeu]]}, 0 annotation ({niveau:.2f})",
                    (sous.n_annotes.min(), niveau), xytext=(2, 4), textcoords="offset points",
                    ha="left", va="bottom", fontsize=9, color=ENCRE2)
        bas, haut = ax.get_ylim()
        ax.set_ylim(bas, haut + 0.08 * (haut - bas))   # place pour l'étiquette du repère
        ax.set_title(titre, fontsize=12, color=ENCRE, loc="left")
        ax.set_xlabel("Nombre d'exemples annotés", fontsize=10, color=ENCRE2)
        ax.grid(axis="y", color=GRILLE, lw=0.8)
        ax.tick_params(colors=ENCRE2, labelsize=9)
        for cote in ("top", "right"):
            ax.spines[cote].set_visible(False)
        for cote in ("left", "bottom"):
            ax.spines[cote].set_color("#c2c2c2")
    fig.suptitle(f"{NOMS_JEUX[jeu]} — {NOMS_MODELES[nom_modele].lower()}, "
                 f"moyenne ± écart-type sur {sous.rep.nunique()} répétitions",
                 fontsize=11, color=ENCRE2, x=0.01, ha="left")
    fig.legend(*axes[0].get_legend_handles_labels(), frameon=False, fontsize=10, ncol=4,
               loc="lower center", handlelength=3.5)
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    for ext in ("pdf", "png"):
        fig.savefig(RESULTATS / "figures" / f"at_{jeu}_{nom_modele}_{budget}.{ext}", dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--modele", default="regression_logistique",
                    choices=["regression_logistique", "naive_bayes", "random_forest"])
    ap.add_argument("--budget", type=int, default=300, help="nombre d'exemples ajoutés un par un")
    ap.add_argument("--rep", type=int, default=20, help="nombre de découpages (20, comme Onita)")
    ap.add_argument("--figures-seulement", action="store_true",
                    help="redessiner les figures à partir des CSV déjà calculés")
    a = ap.parse_args()
    suffixe = f"{a.modele}_{a.budget}"

    if a.figures_seulement:
        df = pd.read_csv(RESULTATS / f"at_courbes_{suffixe}.csv")
        direct = pd.read_csv(RESULTATS / f"at_transfert_direct_{suffixe}.csv")
    else:
        for jeu in AUTRE:
            preparer_source(jeu)
        print("Entraînement des comités…")
        comites = {jeu: entrainer_comite(jeu) for jeu in AUTRE}

        scores, direct, diag = {}, [], []
        for jeu in AUTRE:
            textes, _ = charger(jeu)
            scores[jeu] = {}
            for version, source in [("at_meme", jeu), ("at_autre", AUTRE[jeu])]:
                p1 = probas_comite(comites[source], textes)
                scores[jeu][version] = score_at(p1)
                direct += transfert_direct(jeu, version, p1, a.rep)
                diag.append(diagnostic(jeu, version, source, p1, scores[jeu][version], a.budget))
        direct = pd.DataFrame(direct)
        direct.to_csv(RESULTATS / f"at_transfert_direct_{suffixe}.csv", index=False)
        pd.DataFrame(diag).round(4).to_csv(RESULTATS / f"at_diagnostic_{suffixe}.csv", index=False)

        res = Parallel(n_jobs=-1, verbose=5)(
            delayed(un_decoupage)(jeu, rep, a.modele, a.budget, scores[jeu])
            for jeu in AUTRE for rep in range(a.rep))
        df = pd.DataFrame([p for course in res for p in course])
        df.to_csv(RESULTATS / f"at_courbes_{suffixe}.csv", index=False)

    stats = statistiques(df)
    stats.round(4).to_csv(RESULTATS / f"at_stats_{suffixe}.csv", index=False)
    for jeu in AUTRE:
        tracer(df, direct, jeu, a.modele, a.budget)

    pd.set_option("display.width", 200, "display.max_columns", 20)
    print("\nComparaison des règles (aire sous la courbe, accuracy)")
    print(stats[stats.metrique == "accuracy"][["jeu", "regle_a", "regle_b", "gain_moyen", "courses_gagnees",
                                               "p_wilcoxon", "p_holm"]].round(4).to_string(index=False))
    print("\nTransfert direct, sans annotation cible (moyenne sur les jeux de test)")
    print(direct.groupby(["jeu", "comite"])[["accuracy", "f1"]].mean().round(3).to_string())
    n0 = df.n_annotes.min()
    pts = sorted({n0, n0 + min(50, a.budget), n0 + a.budget})
    print("\nAccuracy moyenne selon le nombre d'exemples annotés")
    tab = df[df.n_annotes.isin(pts)].groupby(["jeu", "regle", "n_annotes"])["accuracy"].mean()
    print(tab.unstack("n_annotes").round(3).to_string())
