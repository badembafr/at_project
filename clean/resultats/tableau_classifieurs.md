
### SMS Spam

| Classifieur | Onita (accuracy) | Nous, 50 ex. | Nous, tout |
|---|---|---|---|
| Régression logistique | 0.733 | acc 0.872 ± 0.004 · F1 0.110 | acc 0.980 ± 0.003 · F1 0.922 |
| Naive Bayes | 0.664 | acc 0.886 ± 0.007 · F1 0.252 | acc 0.986 ± 0.003 · F1 0.948 |
| Random forest | 0.867 | acc 0.869 ± 0.001 · F1 0.038 | acc 0.977 ± 0.004 · F1 0.903 |
| Toujours la classe majoritaire | — | acc 0.866 ± 0.000 · F1 0.000 | acc 0.866 ± 0.000 · F1 0.000 |

### IMDB

| Classifieur | Onita (accuracy) | Nous, 50 ex. | Nous, tout |
|---|---|---|---|
| Régression logistique | 0.532 | acc 0.617 ± 0.029 · F1 0.620 | acc 0.856 ± 0.012 · F1 0.858 |
| Naive Bayes | 0.524 | acc 0.608 ± 0.085 · F1 0.519 | acc 0.834 ± 0.013 · F1 0.825 |
| Random forest | 0.536 | acc 0.584 ± 0.031 · F1 0.549 | acc 0.826 ± 0.008 · F1 0.826 |
| Toujours la classe majoritaire | — | acc 0.499 ± 0.000 · F1 0.000 | acc 0.501 ± 0.000 · F1 0.668 |

### Amazon

| Classifieur | Onita (accuracy) | Nous, 50 ex. | Nous, tout |
|---|---|---|---|
| Régression logistique | 0.697 | acc 0.613 ± 0.027 · F1 0.614 | acc 0.853 ± 0.009 · F1 0.852 |
| Naive Bayes | 0.693 | acc 0.610 ± 0.049 · F1 0.515 | acc 0.832 ± 0.009 · F1 0.825 |
| Random forest | 0.751 | acc 0.585 ± 0.044 · F1 0.558 | acc 0.824 ± 0.011 · F1 0.818 |
| Toujours la classe majoritaire | — | acc 0.504 ± 0.000 · F1 0.000 | acc 0.504 ± 0.000 · F1 0.000 |

Naive Bayes : Onita utilise la version gaussienne, nous la version multinomiale (adaptée aux comptages de mots).