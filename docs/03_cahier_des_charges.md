# Cahier des charges

Tout ce qui suit est fixé **avant** le premier entraînement. Les règles sont écrites dans `src/regles.py` et vérifiées par des tests. Un changement doit être expliqué dans la section [Modifications](#modifications).

## But

Aider un ingénieur procédé à choisir les zones à vérifier sur chaque couche. L'outil propose, l'humain décide.

Question : un U-Net léger (réseau de neurones qui donne une classe à chaque pixel) repère-t-il les anomalies mieux qu'une méthode simple, et avec combien de fausses alertes par couche ?

## Classes

| Classe du modèle | Classes d'origine | Part des pixels | Défauts à trouver | Groupes | Évaluation |
|---|---|---:|---:|---:|---|
| Poudre | 0 | 77,68 % | – | 14 | Référence |
| Pièce | 1 | 13,31 % | – | 14 | Référence |
| Traînée du racleur | 3 | 0,25 % | 92 | 12 | Possible |
| Étalement incomplet | 4 | 3,55 % | 13 | 9 | Possible, mais peu de cas |
| Pièce qui dépasse | 5 et 7 | 1,05 % | 225 | 14 | Fragile : 83,1 % des pixels viennent d'un groupe |
| Débris | 6 | 0,47 % | 195 | 7 | Fragile : 64,7 % des pixels viennent d'un groupe |
| Suie | 8 | 3,69 % | – | 14 | Mesurée, sans alerte |

- **Gonflement et surélévation sont réunis** en « pièce qui dépasse ». Dans les deux cas, le métal sort de la poudre et reste clair après l'étalement. La surélévation seule dépendait à 88,3 % d'une couche.
- **La suie ne déclenche pas d'alerte.** Elle est présente dans les 20 couches : elle n'aide pas à choisir lesquelles vérifier. Sa surface reste mesurée.
- **Le saut du racleur est absent** : aucun exemple, donc aucune évaluation possible.

Une classe est dite *fragile* quand plus de la moitié de ses pixels viennent d'un seul groupe de couches.

## Ce qu'on appelle un défaut

Un pixel mesure environ 0,1 mm. Le jeu de données ne le dit pas : c'est la valeur donnée par le [brevet](https://patents.google.com/patent/US11458542B2/en) (110 µm) pour la même machine, le même acier et la même taille d'image.

| Règle | Valeur | Raison |
|---|---|---|
| Taches réunies en un seul défaut | Même classe, 20 pixels d'écart ou moins (environ 2 mm) | Un nuage de points se vérifie en une fois |
| Surface minimale | 100 pixels (environ 1 mm²) | Écarte les points isolés, garde au moins 95 % des pixels de chaque classe de défaut |
| Défaut **trouvé** | Au moins 20 % de ses pixels sont signalés, quelle que soit la classe donnée | L'outil doit montrer l'endroit, pas dessiner un contour parfait |
| Défaut **bien nommé** | Au moins 20 % de ses pixels ont la bonne classe | Compté à part |
| **Fausse alerte** | Moins de 20 % de l'alerte se trouve à 5 pixels ou moins d'un vrai défaut | Le bord des annotations est imprécis |

Ces règles donnent **525 défauts** à trouver, avec une médiane de 13,5 par couche. Les résultats seront aussi publiés pour des surfaces minimales de 50 pixels (736 défauts) et 200 pixels (397), afin de montrer l'effet de ce choix.

## Mesures

| Mesure | Ce qu'elle dit |
|---|---|
| **F1 moyen des 4 classes de défaut** (mesure principale) | Équilibre entre défauts manqués et pixels signalés à tort, chaque classe comptant autant |
| Précision, rappel, F1 et IoU par classe | Détail, y compris pour la suie |
| Défauts trouvés et bien nommés | Ce que verrait l'ingénieur |
| Fausses alertes par couche | Moyenne et médiane |
| Surface des fausses alertes | Part de la couche signalée à tort |
| Temps par couche | Sur le PC, sans carte graphique |

La **précision** est la part des pixels signalés qui sont justes. Le **rappel** est la part des vrais pixels retrouvés. Le **F1** combine les deux. L'**IoU** est la surface commune divisée par la surface totale des deux zones.

La surface des fausses alertes sert de garde-fou : une méthode qui signalerait toute l'image trouverait tous les défauts avec une seule « alerte » géante.

Le taux global de pixels justes ne sera pas utilisé : répondre toujours « poudre » donnerait 77,7 %.

## Objectifs

Ces seuils sont des choix de ce projet, pas des normes industrielles.

1. **Mieux que la méthode simple.** Le F1 moyen du U-Net dépasse celui du Random Forest d'au moins 0,05, et reste supérieur dans au moins 95 % des tirages (*bootstrap* : on recalcule l'écart en tirant au sort les 14 groupes, avec remise).
2. **Utile.** Au moins 70 % des défauts trouvés, avec une médiane de 5 fausses alertes par couche au plus, et 1 % de la surface au plus.
3. **Assez rapide.** 60 secondes par couche au plus, sur le PC.

Le seuillage d'Otsu ne sait pas nommer les classes : il sera comparé seulement sur « défaut ou non ».

Si un objectif n'est pas atteint, le résultat sera publié tel quel, avec une explication.

## Règles de test

1. Validation croisée en 5 parties : chaque couche est testée une seule fois, par un modèle qui ne l'a jamais vue.
2. Les couches d'un même groupe restent dans la même partie.
3. À chaque tour : 3 parties pour apprendre, 1 pour régler, 1 pour tester.
4. Les trois méthodes utilisent les mêmes parties et les mêmes couches.
5. Les pixels non annotés sont ignorés, à l'entraînement comme au test.
6. Les images ne sont pas réduites, car les longues traînées font environ 5 pixels de haut.
7. Le hasard est fixé (graine 42).

## Limites de la version 1

- **Peu de données** : 20 couches, 14 groupes, une seule machine et un seul acier.
- **Aucune couche sans défaut** : avec ces règles, chaque couche en contient au moins un. On ne pourra pas dire combien de couches saines seraient signalées à tort.
- **Annotations** : faites par des experts, mais sans mesure de leur accord. Une partie des « erreurs » pourrait venir d'elles.
- **Pas d'évolution dans le temps** : les couches ne se suivent pas.
- **Surface seulement** : aucun lien prouvé avec la qualité interne de la pièce.
- **Une seule graine** : la part du hasard dans l'entraînement ne sera pas mesurée.
- **Score de risque** : ce sera un indicateur construit, avec des poids expliqués, pas une probabilité de défaut.
- **Hors du projet** : branchement à une machine, faisceau d'électrons, projection de liant.

## Modifications

Aucune règle n'a été modifiée.

Précisions ajoutées à l'évaluation finale, **avant** de calculer les scores de test, sur des points laissés ouverts :

- **Part de défauts trouvés** : calculée sur l'ensemble des défauts des 20 couches.
- **Surface des fausses alertes** : pixels signalés à tort divisés par les pixels annotés, sur l'ensemble des 20 couches.
- **Bootstrap** : 10 000 tirages.
- **Temps** : de la lecture des photos au masque final, médiane sur 3 couches, sans autre calcul en cours. Le chargement du modèle n'est pas compté.
- **Analyse de 20 erreurs du U-Net** : les 10 plus grands défauts manqués et les 10 plus grandes fausses alertes, avec 2 erreurs de chaque type par couche au plus.
- **Otsu** : ses alertes n'ont pas de nom, elles sont comptées comme une seule classe.
