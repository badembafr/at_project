# Reproduction d'Onita (2023) — étape 1 : hasard contre incertitude

Projet de Méthodologie de la recherche, M2 Informatique et Big Data, Université Paris 8
(Bademba SANGARE, Yohann BOGAERT — 2026-2027).

Ce dossier contient les scripts propres pour reproduire les **deux premières étapes**
du protocole d'Onita (2023), en sac de mots :

1. comparer des classifieurs (ses tableaux 1 à 3) ;
2. comparer deux règles de sélection en apprentissage actif, **hasard** et **incertitude** (sa figure 1).

Le script 04 ajoute l'**étape 2** du projet : le critère AT et le transfert entre domaines (IMDB ↔ Amazon).
Le script 06 calcule les vecteurs Sentence-BERT de l'**étape 3** (H2), que le script 04 utilise ensuite.

## Installation

```bash
pip install -r requirements.txt
```

Pour Sentence-BERT seulement (PyTorch en version processeur, plus légère) :

```bash
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install sentence-transformers
```

## Lancer, dans l'ordre (depuis ce dossier `clean/`)

| Script | Ce qu'il fait | Durée* |
|---|---|---|
| `python src/01_telecharger_donnees.py` | Télécharge SMS Spam, IMDB et Amazon et crée `data/<jeu>.csv` (colonnes `text`, `label`) | < 1 min |
| `python src/02_comparer_classifieurs.py` | Tableau des classifieurs : 50 exemples contre tout le jeu, comparé aux chiffres d'Onita | ~20 s |
| `python src/03_apprentissage_actif.py` | Courbes hasard contre incertitude (régression logistique, 300 ajouts), aire sous la courbe et test de Wilcoxon | ~3 min |
| `python src/03_apprentissage_actif.py --modele random_forest --budget 50` | Même chose avec le protocole exact d'Onita (random forest, 50 ajouts) | ~1 min |
| `python src/04_critere_at.py` | Critère AT avec un comité du même domaine puis d'un autre domaine, comparé au hasard, à l'incertitude et au transfert direct (20 découpages) | ~1 h sur 12 processus avant accélération du code |
| `python src/04_critere_at.py --representation tfidf` | Variante TF-IDF : même expérience, avec des textes ramenés à la même norme, puis comparaison avec les comptages | ~3 min sur 12 processus |
| `python src/04_critere_at.py --comite calibre` | Même expérience, avec les trois membres du comité calibrés | quelques minutes |
| `python src/06_calculer_vecteurs.py` | Un vecteur Sentence-BERT par texte (à faire une seule fois) | dépend du processeur |
| `python src/04_critere_at.py --representation sbert` | Même expérience avec Sentence-BERT, puis comparaison avec les comptages | quelques minutes |
| `python src/05_analyser_choix_at.py` | Quels textes AT choisit-il, et que devient le classifieur ensuite ? | < 1 min |
| `python src/07_source_et_cible.py` | Entraîner sur la source (autre domaine) et la cible, comparé à la cible seule (Sentence-BERT) | quelques minutes |

\* sur un portable à 10 cœurs. Option `--figures-seulement` : redessine les figures sans recalculer.

## Choix méthodologiques (ce qu'on corrige par rapport à l'article)

- **Mêmes découpages pour toutes les règles** : 10 découpages figés par une graine
  (test 20 %, 50 exemples initiaux, réservoir = le reste). Les deux règles partent donc
  exactement du même point, contrairement aux courbes d'Onita.
- **Annotation simulée** : les étiquettes du réservoir sont cachées et « révélées »
  quand la règle choisit un exemple.
- **Découpages stratifiés** : le jeu initial contient toujours les deux classes
  (indispensable pour SMS Spam, 13 % de spams).
- **Dispersion affichée** : moyenne ± écart-type sur les 10 découpages.
- **Test statistique** : aire sous la courbe par découpage, puis test de Wilcoxon apparié.
- **Repères** : « plafond » (classifieur entraîné sur tout) et, pour SMS Spam,
  « toujours normal » (classe majoritaire, environ 87 % d'accuracy).
- **F1** en plus de l'accuracy, car l'accuracy est trompeuse quand une classe est rare.
- **Naive Bayes multinomial** (adapté aux comptages de mots) au lieu du gaussien d'Onita.

## Fichiers produits (`resultats/`)

- `tableau_classifieurs.md` / `.csv` : résultat du script 02 ;
- `courbes_<modele>_<budget>.csv` : chaque point de chaque courbe ;
- `references_<modele>_<budget>.csv` : plafond et classe majoritaire par découpage ;
- `stats_<modele>_<budget>.csv` : aires sous la courbe, gain, test de Wilcoxon ;
- `at_courbes_…`, `at_stats_…`, `at_transfert_direct_…`, `at_diagnostic_…` (`<modele>_<budget>.csv`) : résultats du script 04 (préfixes `tfidf_`, `sbert_` et `calibre_` pour les variantes) ;
- `at_comparaison_…` : gain de chaque règle sur le hasard, référence contre variante ;
- `analyse_at_…` : résultats du script 05 ;
- `source_cible_…` : résultats du script 07 ;
- `figures/at_<jeu>_<modele>_<budget>.pdf` / `.png` : les courbes du script 04 ;
- `figures/courbe_<jeu>_<modele>_<budget>.pdf` / `.png` : les courbes.

## Organisation du code

- `src/commun.py` : chargement, découpages, sac de mots, classifieurs, boucle d'apprentissage actif ;
- `src/01_…`, `src/02_…`, `src/03_…` : un script par étape.
