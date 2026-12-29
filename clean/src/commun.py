"""Fonctions partagées par les scripts : données, découpages, représentation, modèles."""

import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse import issparse
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB

RACINE = Path(__file__).resolve().parent.parent
DATA = RACINE / "data"
RESULTATS = RACINE / "resultats"

JEUX = ["sms", "imdb", "amazon"]
NOMS_JEUX = {"sms": "SMS Spam", "imdb": "IMDB", "amazon": "Amazon"}
PART_TEST = 0.2   # 20 % des documents servent uniquement à l'évaluation
N_INITIAL = 50    # comme Onita : on part de 50 exemples annotés


def cles(textes) -> np.ndarray:
    """Empreinte de chaque texte, pour retrouver son vecteur Sentence-BERT."""
    return np.array([hashlib.sha1(str(t).encode()).hexdigest() for t in textes])


class VecteursSbert:
    """Vecteurs Sentence-BERT calculés par le script 06, avec les méthodes d'un vectoriseur.

    Le modèle est pré-entraîné et figé : `fit` n'apprend rien, il charge les vecteurs.
    """

    def fit(self, textes):
        fichiers = sorted((DATA / "vecteurs").glob("*.npz"))
        if not fichiers:
            raise FileNotFoundError("Vecteurs absents : lancer d'abord python src/06_calculer_vecteurs.py")
        self.vecteurs, encodeurs = {}, set()
        for f in fichiers:
            z = np.load(f)
            encodeurs.add(str(z["encodeur"]))
            self.vecteurs.update(zip(z["cles"], z["vecteurs"].astype(float)))
        if len(encodeurs) > 1:
            raise ValueError(f"Vecteurs issus de modèles différents : {encodeurs}. Relancer le script 06.")
        return self

    def transform(self, textes):
        try:
            return np.array([self.vecteurs[c] for c in cles(textes)])
        except KeyError:
            raise KeyError("Des textes n'ont pas de vecteur : relancer python src/06_calculer_vecteurs.py") from None

    def fit_transform(self, textes):
        return self.fit(textes).transform(textes)


REPRESENTATIONS = {"comptages": CountVectorizer, "tfidf": TfidfVectorizer, "sbert": VecteursSbert}


def charger(nom: str) -> tuple[np.ndarray, np.ndarray]:
    df = pd.read_csv(DATA / f"{nom}.csv")
    return df["text"].to_numpy(), df["label"].to_numpy()


def decoupage(y: np.ndarray, graine: int) -> dict[str, np.ndarray]:
    """Découpage figé par la graine : test (20 %), jeu initial (50 ex.), réservoir (le reste).

    Les découpages sont stratifiés pour garder la proportion de chaque classe ; ainsi
    le jeu initial contient toujours les deux classes, même pour SMS Spam (13 % de spams).
    Toutes les règles de sélection utilisent exactement le même découpage pour une
    graine donnée : les courbes partent donc du même point.
    """
    idx = np.arange(len(y))
    idx_train, idx_test = train_test_split(idx, test_size=PART_TEST, stratify=y, random_state=graine)
    idx_init, idx_pool = train_test_split(
        idx_train, train_size=N_INITIAL, stratify=y[idx_train], random_state=graine
    )
    return {"test": idx_test, "initial": idx_init, "reservoir": idx_pool}


def sac_de_mots(textes: np.ndarray, d: dict[str, np.ndarray], representation: str = "comptages"):
    """Représentation des textes.

    "comptages" : comme Onita (CountVectorizer par défaut) ; un texte long a de grandes valeurs.
    "tfidf"     : comptages pondérés par la rareté du mot, puis ramenés à une norme de 1 ;
                  un texte long ne pèse alors pas plus qu'un texte court.
    "sbert"     : un vecteur Sentence-BERT par texte, de norme 1 (script 06).

    Le vocabulaire est appris sur la partie entraînement (initial + réservoir), qui est
    disponible sans étiquettes ; le jeu de test n'est jamais vu.
    """
    vect = REPRESENTATIONS[representation]()
    idx_train = np.concatenate([d["initial"], d["reservoir"]])
    vect.fit(textes[idx_train])
    return vect.transform(textes)


def modele(nom: str, graine: int = 0, equilibre: bool = False):
    """Les classifieurs utilisés. Naive Bayes multinomial = la version adaptée aux comptages de mots.

    `equilibre` (régression logistique seulement) donne le même poids total aux deux classes.
    """
    if nom == "regression_logistique":
        return LogisticRegression(max_iter=2000, class_weight="balanced" if equilibre else None)
    if nom == "naive_bayes":
        return MultinomialNB()
    if nom == "random_forest":
        return RandomForestClassifier(n_estimators=100, n_jobs=-1, random_state=graine)
    if nom == "classe_majoritaire":
        return DummyClassifier(strategy="most_frequent")
    raise ValueError(nom)


NOMS_MODELES = {
    "regression_logistique": "Régression logistique",
    "naive_bayes": "Naive Bayes",
    "random_forest": "Random forest",
    "classe_majoritaire": "Toujours la classe majoritaire",
}


def evaluer(clf, X, y) -> dict[str, float]:
    pred = clf.predict(X)
    return {"accuracy": accuracy_score(y, pred), "f1": f1_score(y, pred, zero_division=0)}


def entrainer(clf, X, y):
    """clf.fit(X, y), en plus rapide pour la régression logistique, sans changer le résultat.

    Un mot absent de tous les exemples annotés reçoit un poids nul (pénalité L2). On entraîne donc
    seulement sur les mots présents, puis on remet les autres poids à zéro.
    """
    if not isinstance(clf, LogisticRegression) or not issparse(X):
        return clf.fit(X, y)
    presents = np.unique(X.indices)
    clf.fit(X[:, presents], y)
    poids = np.zeros((clf.coef_.shape[0], X.shape[1]))
    poids[:, presents] = clf.coef_
    clf.coef_, clf.n_features_in_ = poids, X.shape[1]
    return clf


def boucle_active(X, y, d, regle: str, nom_modele: str, budget: int, graine: int,
                  scores: np.ndarray | None = None, equilibre: bool = False) -> list[dict]:
    """Boucle d'apprentissage actif sur réservoir, annotation simulée.

    À chaque itération : on entraîne le classifieur sur les exemples annotés, on l'évalue
    sur le jeu de test, puis la règle choisit UN exemple du réservoir dont on « révèle »
    l'étiquette (elle était cachée jusque-là).
      - "hasard"      : un exemple tiré au hasard ;
      - "incertitude" : l'exemple dont la probabilité prédite est la plus proche de 0,5
                        (= entropie maximale en binaire, équation (1) d'Onita) ;
      - "score_fixe"  : l'exemple au score le plus élevé, `scores` étant calculé une fois pour
                        toutes avant la boucle (un score par document). C'est le cas du critère
                        AT : le comité est figé, donc le classement ne change jamais.
    Renvoie une liste de budget + 1 points : le point 0 correspond aux 50 exemples initiaux,
    identiques pour toutes les règles.
    """
    rng = np.random.default_rng(graine)
    annotes = list(d["initial"])
    reservoir = d["reservoir"].copy()
    courbe = []
    for t in range(budget + 1):
        clf = modele(nom_modele, graine, equilibre)
        if nom_modele == "random_forest":
            clf.set_params(n_jobs=1)  # la parallélisation se fait déjà sur les répétitions
        entrainer(clf, X[annotes], y[annotes])
        courbe.append({"n_annotes": len(annotes), **evaluer(clf, X[d["test"]], y[d["test"]])})
        if t == budget:
            break
        if regle == "hasard":
            k = rng.integers(len(reservoir))
        elif regle == "incertitude":
            u = np.abs(clf.predict_proba(X[reservoir])[:, 1] - 0.5)
            k = rng.choice(np.flatnonzero(u == u.min()))  # ex aequo départagés au hasard
        elif regle == "score_fixe":
            k = int(np.argmax(scores[reservoir]))
        else:
            raise ValueError(regle)
        annotes.append(reservoir[k])
        reservoir = np.delete(reservoir, k)
    return courbe
