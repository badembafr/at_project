# Notes d'exploration (dossier de tests)

Ce dossier sert à essayer des choses ; les scripts propres sont dans `../clean/`.
Les explorations réutilisent `../clean/src/commun.py` et les données de `../clean/data/`
(lancer d'abord `python ../clean/src/01_telecharger_donnees.py`).

## Exploration 1 — les 7 classifieurs d'Onita (`explo_01_classifieurs_onita.py`)

7 classifieurs + repère « classe majoritaire », 3 tailles d'entraînement (50, 500, tout),
5 découpages. Résultats : `resultats/explo_01_resume.csv`.

Accuracy moyenne (régression logistique) :

| Jeu | Onita | 50 ex. | 500 ex. | tout |
|---|---|---|---|---|
| SMS Spam | 0,733 | 0,869 | 0,954 | 0,982 |
| IMDB | 0,532 | 0,604 | 0,765 | 0,860 |
| Amazon | 0,697 | 0,620 | 0,776 | 0,858 |

À retenir :
- avec tout le jeu, tous les bons classifieurs (régression logistique, SVM linéaire, MLP, NB multinomial)
  sont à 0,83-0,99 : très loin des 0,51-0,87 d'Onita ;
- sur SMS Spam avec 50 exemples, le random forest (0,868, F1 0,02) répond presque toujours « normal » :
  c'est exactement le 0,867 qu'Onita présente comme son meilleur modèle ;
- IMDB chez Onita (~0,53) est plus bas que tout ce qu'on obtient, même avec 50 exemples ;
- le Naive Bayes gaussien (celui d'Onita) est mauvais sur des comptages de mots (0,87 sur SMS avec tout le jeu,
  contre 0,99 pour le multinomial ; testé sur les 3 000 mots les plus fréquents car il exige une matrice dense)
  → on garde le multinomial ;
- les KNN sont mauvais en sac de mots (0,61 sur IMDB avec tout le jeu), alors qu'Onita les retient pour Amazon.

## Exploration 2 — hasard contre incertitude (`explo_02_courbes.py`)

Régression logistique, 300 ajouts, 10 découpages (`resultats/explo_02_regression_logistique_300.csv`) :

| Jeu | aire hasard (F1) | aire incertitude (F1) | F1 à 100 annotés (hasard → incertitude) |
|---|---|---|---|
| SMS Spam | 0,548 | 0,854 | 0,39 → 0,81 |
| IMDB | 0,702 | 0,707 | 0,66 → 0,66 |
| Amazon | 0,709 | 0,724 | 0,67 → 0,69 |

Random forest, 50 ajouts = protocole d'Onita (`resultats/explo_02_random_forest_50.csv`) :
- SMS Spam : le hasard reste plat (accuracy 0,87, F1 ≈ 0,1), l'incertitude monte (accuracy 0,95, F1 0,75)
  → **même allure que la figure 1B d'Onita**, mais à un niveau plus haut ;
- IMDB / Amazon : gains faibles, pas significatifs avec seulement 50 ajouts.

## Choix pour la séance de suivi

- **Jeu le plus parlant : SMS Spam** (gain énorme, 10 découpages sur 10, p = 0,002) → figure principale.
- **IMDB et Amazon** : gain réel mais faible (+1 à 1,5 point) → à mentionner honnêtement ;
  c'est cohérent avec l'état de l'art (Ghose et Nguyen) et ça motive la suite (AT, Sentence-BERT).
- **Classifieur de la boucle : régression logistique** (rapide, vraies probabilités, meilleur en sac de mots).
- **Budget : 300 ajouts** plutôt que 50 : avec 50, les courbes d'IMDB et d'Amazon n'ont pas le temps de se séparer.

## Idées testables plus tard

- TF-IDF au lieu du comptage brut ; `min_df=2` pour réduire le vocabulaire ;
- sélection par lots (10 exemples à la fois) pour accélérer ;
- regarder les SMS choisis par l'incertitude (sont-ils des spams « limites » ?).
