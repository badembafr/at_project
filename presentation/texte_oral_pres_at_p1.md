# Texte à dire — séance de suivi

**Durée totale : environ 4 min 50**, puis les questions.
Yohann : environ 2 min 35 · Bademba : environ 2 min 15.

| Ordre | Qui | Diapositive | Durée |
|---|---|---|---|
| 1 | Yohann | Titre + 1/3 « Où en sommes-nous ? » | 1 min 20 |
| 2 | Bademba | 2/3 « Résultat 1 : le tableau des classifieurs » | 1 min 45 |
| 3 | Yohann | 3/3 « Résultat 2 : hasard ou incertitude » | 1 min 15 |
| 4 | Bademba | 3/3 (suite) : la suite du projet + conclusion | 30 s |

---

## 1. Titre + diapositive 1/3 — (Yohann) — 1 min 20

> Bonjour. Nous allons vous présenter où nous en sommes dans notre contribution. Pour rappel, notre projet
> consiste à reproduire puis prolonger l'article d'Onita, publié en 2023, qui combine apprentissage actif
> et apprentissage par transfert pour classer des textes.
>
> D'abord, ce qui est fait. L'état de l'art est rédigé sous forme de chapitre, comme vous l'aviez demandé,
> et nous avons appliqué vos conseils : nous avons ajouté des figures et des tableaux de synthèse,
> et nous avons enrichi le texte.
> Il nous a permis de poser notre problématique et trois hypothèses. La première : on retrouve les résultats
> d'Onita. La deuxième : ces résultats tiennent-ils avec une meilleure représentation du texte ?
> La troisième : tiennent-ils quand on transfère d'un domaine à un autre ?
>
> Ensuite, nous avons codé les expériences sur trois jeux de données : 5 574 SMS, dont 13 % de spams,
> 5 000 critiques de films IMDB et 5 000 avis Amazon. À chaque fois, 80 % des textes servent à entraîner
> et 20 % à tester, et on répète l'expérience 10 fois pour vérifier que les résultats sont stables.
>
> Notre plan a trois étapes. Aujourd'hui, nous présentons les premiers résultats de la première :
> reproduire l'expérience d'Onita.

---

## 2. Diapositive 2/3 — (Bademba) — 1 min 45

> La première étape d'Onita consiste à choisir le meilleur classifieur pour chaque jeu de données.
> Elle le fait dans les tableaux 1, 2 et 3 de son article, page 5. Nous avons refait cette comparaison.
>
> Dans notre tableau, la première colonne donne le score de son meilleur modèle, en pourcentage de bonnes
> réponses. Les deux autres colonnes donnent nos résultats avec une régression logistique : entraînée sur
> seulement 50 exemples, puis sur tout le jeu d'entraînement, environ 4 000 textes.
>
> Nous avons fait quatre observations.
>
> D'abord, avec tout le jeu, nous observons de meilleurs résultats : entre 10 et 32 points de plus.
> Par exemple, sur IMDB, 85,6 % contre 53,6 %.
>
> Ensuite, sur les SMS, 87 % des messages ne sont pas des spams. Un modèle qui répond toujours « pas spam »,
> sans même lire le message, obtient donc déjà 86,6 %. C'est très proche de son meilleur modèle, à 86,7 %.
>
> Troisièmement, dans ses tableaux, l'arbre de décision et la forêt aléatoire ont exactement les mêmes scores,
> ce qui est surprenant.
>
> Enfin, l'article ne précise ni sur combien d'exemples les modèles sont entraînés, ni sur combien ils sont
> testés, ce qui rend la comparaison difficile. Notre hypothèse est qu'elle a utilisé très peu d'exemples
> d'entraînement, mais nous ne pouvons pas l'affirmer.
>
> Ce tableau montre aussi l'intérêt du sujet : passer de 50 exemples à tout le jeu fait gagner jusqu'à
> 24 points. C'est cet écart que l'apprentissage actif cherche à réduire, avec peu d'annotations.

---

## 3. Diapositive 3/3 — (Yohann) — 1 min 15

> La deuxième étape d'Onita compare deux façons de choisir les exemples à faire annoter : au hasard,
> ou par incertitude, c'est-à-dire en choisissant l'exemple sur lequel le modèle hésite le plus.
> Nous comparons avec sa figure 1B, page 6, sur les SMS.
>
> Sur notre figure, en bleu l'incertitude, en orange le hasard. On part des mêmes 50 exemples annotés,
> puis on en ajoute 300, un par un. La bande colorée montre la variation sur les 10 répétitions.
> À gauche, le F1, qui mesure la détection des spams ; à droite, le pourcentage de bonnes réponses.
>
> La courbe bleue monte beaucoup plus vite. Concrètement, ce que le hasard obtient avec 350 annotations,
> l'incertitude l'obtient avec seulement 85 : quatre fois moins de travail d'annotation.
> Et ce résultat se retrouve sur les 10 répétitions.
>
> Sur IMDB et Amazon, la tendance est la même, mais le gain est plus faible : environ 2 points.
> Donc on retrouve bien la tendance d'Onita : l'incertitude fait mieux que le hasard.

---

## 4. Diapositive 3/3, suite — (Bademba) — 30 s

> Pour la suite, nous allons ajouter le critère AT, la contribution d'Onita. Il utilise un comité de modèles
> entraînés sur un autre jeu d'avis, par exemple IMDB pour aider sur Amazon : c'est là que nous testerons
> vraiment le transfert. Ensuite, nous remplacerons le sac de mots par Sentence-BERT, pour voir si l'écart
> entre les méthodes se maintient. Merci, nous sommes prêts pour vos questions.

---

## Questions possibles et réponses

**« C'est quoi, répondre toujours "pas spam" ? »**
> Un modèle qui ne lit pas le message et donne toujours la même réponse. Comme 87 % des SMS ne sont pas
> des spams, il a raison 87 % du temps. C'est le score minimum à battre.

**« Pourquoi une régression logistique et pas le random forest d'Onita ? »**
> Pour l'incertitude, il faut des probabilités fiables, et la régression logistique en donne. Elle est aussi
> rapide à réentraîner à chaque ajout, et c'est un des meilleurs modèles sur nos données. Nous avons quand même
> refait le protocole exact d'Onita avec un random forest : c'est l'annexe A, et on retrouve la même allure
> que sa figure.

**« Les meilleurs modèles sont-ils les mêmes que chez Onita ? »**
> Non. Chez elle : random forest pour SMS et IMDB, k plus proches voisins pour Amazon. Chez nous, avec tout le jeu :
> Naive Bayes pour SMS (98,7 %), perceptron multicouche et régression logistique pour IMDB (86 %),
> régression logistique pour Amazon (85,8 %). Avec tout le jeu, tous les modèles ont des scores plus élevés
> chez nous, y compris ceux qu'elle a retenus.

**« Pourquoi SMS Spam, alors que votre projet porte sur IMDB et Amazon ? »**
> C'est le jeu où Onita observe le plus grand écart, donc le meilleur test pour vérifier notre code.
> IMDB et Amazon restent nos jeux principaux, car il en faut deux du même type pour tester le transfert.
> L'annexe B montre Amazon.

**« Les données SMS sont-elles déséquilibrées ? »**
> Oui : 4 827 messages normaux (87 %) pour 747 spams (13 %). IMDB et Amazon, eux, sont équilibrés, à peu près 50/50.
> Nous n'avons pas rééquilibré, volontairement : dans la réalité, les spams sont rares, et Onita ne rééquilibre pas non plus.
> En revanche, nos découpages sont stratifiés : chaque partie garde la même proportion de 13 % de spams,
> environ 150 spams dans le test et environ 7 dans les 50 exemples de départ. Et c'est pour ce déséquilibre
> qu'on regarde aussi le F1.

**« Pourquoi le F1 en plus du pourcentage de bonnes réponses ? »**
> Parce qu'il n'y a que 13 % de spams : un modèle qui ne trouve aucun spam a déjà 87 % de bonnes réponses.
> Le F1 mesure vraiment la capacité à trouver les spams.

**« Pourquoi 300 ajouts et pas 50 comme Onita ? »**
> Avec 50 ajouts, les courbes d'IMDB et d'Amazon n'ont pas le temps de se séparer. Le protocole à 50 ajouts
> est quand même disponible (annexe A).

**« Vous êtes sûrs qu'Onita a entraîné sur peu d'exemples ? »**
> Non, c'est une hypothèse : l'article ne donne ni la taille d'entraînement ni la taille de test.
> Ce qu'on peut dire, c'est que ses scores ne se retrouvent pas avec tout le jeu. Sur les SMS, notre
> random forest entraîné sur 50 exemples obtient 86,9 %, très proche de ses 86,7 % ; mais sur IMDB et Amazon,
> 50 exemples n'expliquent pas tous ses chiffres.

**« Que signifie "+10 à +32 points" ? »**
> C'est la différence en pourcentage de bonnes réponses entre nos résultats avec tout le jeu et les siens :
> +11 points sur SMS (98,0 % contre 86,7 %), +32 sur IMDB (85,6 % contre 53,6 %), +10 sur Amazon (85,3 % contre 75,1 %).

**« Que signifie "jusqu'à +24 points" ? »**
> C'est ce qu'on gagne en passant de 50 exemples annotés à tout le jeu : sur IMDB, de 61,7 % à 85,6 %.
> L'apprentissage actif cherche à obtenir une bonne partie de ce gain en n'annotant que quelques centaines d'exemples.
