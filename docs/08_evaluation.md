# Évaluation finale

Les trois méthodes sont mesurées sur les 20 couches, chacune prédite par un modèle qui ne l'a jamais vue, ni pour apprendre ni pour régler. Les règles et les objectifs ont été [fixés avant](03_cahier_des_charges.md).

Code : `src/evaluer.py` et `src/analyser_erreurs.py`. Chiffres : [08_evaluation.json](resultats/08_evaluation.json).

## Réponse à la question du projet

**Un U-Net léger repère-t-il les anomalies mieux qu'une méthode simple ?** En moyenne oui, mais l'avantage n'est pas assez solide pour le seuil fixé au départ. Son F1 moyen est de 0,447, contre 0,262 pour la Random Forest. Cette avance se retrouve dans 92,8 % des tirages, et non dans les 95 % demandés.

**Avec combien de fausses alertes ?** 11 par couche en médiane, contre 39 pour la forêt. L'objectif était de 5.

![Scores et fausses alertes](../figures/08_evaluation.png)

## Objectifs

| Objectif | Résultat du U-Net | Atteint ? |
|---|---|---|
| F1 moyen supérieur d'au moins 0,05 à celui de la forêt | + 0,186 | Oui |
| Avantage dans au moins 95 % des tirages | 92,8 % | **Non** |
| Au moins 70 % des défauts trouvés | 73,0 % (383 sur 525) | Oui, de peu |
| Médiane de 5 fausses alertes par couche au plus | 11 | **Non** |
| 1 % de la surface signalée à tort au plus | 1,38 % | **Non** |
| 60 secondes par couche au plus, sur le PC | 77,8 s sur batterie | **Non** ; à mesurer aussi sur secteur |

L'intervalle qui contient 95 % des tirages va de 63,1 % à 80,2 % pour les défauts trouvés. L'objectif de 70 % n'est donc pas garanti sur d'autres couches.

## Scores par pixel

| F1 | Otsu | Random Forest | U-Net |
|---|---:|---:|---:|
| **Moyenne des 4 défauts** | – | 0,262 | **0,447** |
| Traînée du racleur | – | **0,168** | 0,079 |
| Étalement incomplet | – | 0,314 | **0,790** |
| Pièce qui dépasse | – | 0,334 | **0,674** |
| Débris | – | 0,230 | 0,246 |
| Suie (sans alerte) | – | 0,665 | 0,638 |
| Défaut ou non | 0,143 | 0,488 | **0,693** |

| U-Net | Précision | Rappel | F1 | IoU |
|---|---:|---:|---:|---:|
| Traînée du racleur | 0,123 | 0,058 | 0,079 | 0,041 |
| Étalement incomplet | 0,798 | 0,783 | 0,790 | 0,653 |
| Pièce qui dépasse | 0,691 | 0,657 | 0,674 | 0,508 |
| Débris | 0,193 | 0,340 | 0,246 | 0,140 |
| Suie | 0,592 | 0,692 | 0,638 | 0,468 |

Sur les couches de réglage, le U-Net obtenait 0,547. Il perd donc 0,100 sur des couches jamais vues : c'est pour cela qu'un score de réglage ne suffit pas.

## Ce que verrait l'ingénieur

| Sur les 20 couches | Otsu | Random Forest | U-Net |
|---|---:|---:|---:|
| Défauts trouvés, sur 525 | 306 (58,3 %) | **399 (76,0 %)** | 383 (73,0 %) |
| Défauts bien nommés | – | 360 (68,6 %) | 365 (69,5 %) |
| Fausses alertes, total | 800 | 920 | **251** |
| Fausses alertes par couche, médiane | 33,5 | 39 | **11** |
| Surface signalée à tort | 17,75 % | 1,29 % | 1,38 % |

La forêt trouve un peu plus de défauts, mais elle donne 3,7 fois plus de fausses alertes. L'écart vient des traînées :

| Défauts trouvés | À trouver | Random Forest | U-Net |
|---|---:|---:|---:|
| Traînée du racleur | 92 | **58** | 13 |
| Étalement incomplet | 13 | 9 | **12** |
| Pièce qui dépasse | 225 | 224 | 221 |
| Débris | 195 | 108 | **137** |

**Effet de la taille minimale d'un défaut**, pour le U-Net :

| Surface minimale | Défauts | Trouvés | Fausses alertes, médiane |
|---:|---:|---:|---:|
| 50 pixels | 736 | 78,8 % | 23 |
| **100 pixels (règle retenue)** | 525 | 73,0 % | 11 |
| 200 pixels | 397 | 66,8 % | 7 |

Avec 200 pixels, l'objectif de 70 % ne serait pas atteint. Avec aucune des trois tailles, la médiane ne descend à 5 fausses alertes.

## Pourquoi l'avantage du U-Net n'est pas assez solide

Il dépend surtout d'un seul groupe de couches. Le groupe 20-21-22 contient 83,1 % des pixels « pièce qui dépasse », et le U-Net y est bien meilleur que la forêt sur cette classe (F1 de 0,774 contre 0,201).

- Sans ce groupe, l'avance du U-Net tombe de 0,186 à 0,039.
- Sans n'importe quel autre groupe, elle reste entre 0,165 et 0,220.
- Dans les 717 tirages défavorables au U-Net, ce groupe n'est jamais tiré.

Ce calcul a été fait après coup, pour comprendre le résultat. Avec seulement 14 groupes, il faudrait surtout plus de couches pour conclure.

Les scores varient aussi beaucoup d'un tour à l'autre :

| F1 moyen par tour | 1 | 2 | 3 | 4 | 5 |
|---|---:|---:|---:|---:|---:|
| Random Forest | 0,379 | 0,275 | 0,254 | 0,339 | 0,268 |
| U-Net | 0,528 | 0,451 | **0,106** | 0,474 | 0,455 |

Au tour 3, le U-Net s'effondre et passe sous la forêt. Les couches 17 et 33 en sont la cause : sans elles, il obtient 0,286 contre 0,276 pour la forêt. L'analyse des erreurs montre pourquoi.

## Analyse de 20 erreurs

Les erreurs sont choisies par une règle fixée à l'avance : les 10 plus grands défauts manqués et les 10 plus grandes fausses alertes, avec 2 erreurs de chaque type par couche au plus. Ce sont donc les plus **grandes** erreurs, pas les plus fréquentes. Les causes sont jugées à l'œil, sans expert du procédé. Liste complète : [08_erreurs.json](resultats/08_erreurs.json).

### Les 10 plus grandes fausses alertes

![Fausses alertes](../figures/08_fausses_alertes.png)

| Cause probable | Cas | Numéros |
|---|---:|---|
| Bord de l'image, où l'éclairage ou le gris de la poudre change | 8 | 1, 3, 5, 6, 7, 8, 9, 10 |
| Suie prise pour des débris | 1 | 2 |
| Vrai défaut, mais dessiné beaucoup trop grand | 1 | 4 |

**Le bord de l'image est le premier problème.** La bande de 1,5 cm le long des bords représente 24,1 % de la surface, mais 57,9 % de la surface signalée à tort par le U-Net. Dans les 20 couches, la poudre est plus claire en haut de l'image qu'au centre. L'écart est le plus fort sur la couche 17 : le réseau y voit une « pièce qui dépasse », car ce défaut est clair lui aussi.

Au prétraitement, l'éclairage n'avait volontairement pas été corrigé, de peur d'effacer l'étalement incomplet. Ce choix a donc un coût.

### Les 10 plus grands défauts manqués

![Défauts manqués](../figures/08_defauts_manques.png)

| Cause probable | Cas | Numéros |
|---|---:|---|
| Traînée trop fine et peu contrastée | 6 | 2, 3, 6, 8, 9, 10 |
| Débris confondus avec la suie, la poudre ou la pièce | 3 | 4, 5, 7 |
| Bande étroite d'étalement incomplet en haut de l'image | 1 | 1 |

**Les traînées sont le second problème.** Elles font quelques pixels de haut et se distinguent à peine de la poudre. La forêt en trouve plus, probablement parce qu'elle reçoit un indice fait exprès pour les lignes horizontales.

**Débris et suie se ressemblent.** Sur la couche 6, des pièces entières couvertes de résidus sombres sont annotées « débris », et le U-Net y voit de la suie, de la poudre ou de la pièce. L'accord entre experts n'étant pas mesuré, on ne sait pas quelle part vient de l'annotation.

## Temps de calcul

| Temps par couche, sur batterie | Otsu | Random Forest | U-Net |
|---|---:|---:|---:|
| Médiane sur 3 couches (4, 12 et 216) | 0,9 s | 62,7 s | 77,8 s |

Mesuré sur un PC portable sans carte graphique, de la lecture des photos au masque final. Le PC était sur batterie, et Windows ralentit alors le processeur. La mesure sur secteur reste à faire. Chiffres : [08_temps.json](resultats/08_temps.json).

## Ce qu'il faudrait essayer

Ces pistes viennent des erreurs vues sur les couches de test. Les essayer demanderait donc de **nouvelles couches** pour mesurer le gain honnêtement.

1. Donner au U-Net l'indice « ligne horizontale » de la forêt, pour les traînées.
2. Corriger l'éclairage avec une photo de référence de la machine, sans toucher aux défauts.
3. Ajouter des couches avec pièces qui dépassent, pour ne plus dépendre d'un seul groupe.

## Limites

- 20 couches, 14 groupes, une seule machine et un seul acier.
- L'étalement incomplet ne compte que 13 défauts : son bon score reste fragile.
- Toutes les couches contiennent au moins un défaut. On ne sait pas ce que donnerait l'outil sur une couche saine.
- Un seul entraînement par tour : la part du hasard n'est pas mesurée.
