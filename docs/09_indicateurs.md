# Indicateurs par couche

Chaque couche est résumée en quelques nombres, pour aider un ingénieur à choisir laquelle regarder d'abord. Code : `src/indicateurs.py`. Chiffres : [09_indicateurs.json](resultats/09_indicateurs.json).

**Le score de risque n'est pas une probabilité de défaut.** C'est un indicateur construit, avec des poids choisis pour ce projet. Rien ne prouve ici qu'un score élevé correspond à une mauvaise pièce.

## Les indicateurs

| Indicateur | Définition |
|---|---|
| Surface anormale | Part des pixels classés dans un des 4 défauts |
| Nombre de défauts | Selon les [règles fixées](03_cahier_des_charges.md) : au moins 1 mm², taches proches réunies |
| Taille | Médiane et plus grand défaut, en mm² |
| Suie | Part des pixels, mesurée mais absente du score |
| Score de risque | De 0 à 100, expliqué ci-dessous |

Les tailles supposent qu'un pixel mesure 0,1 mm, une valeur tirée du brevet et non du jeu de données.

## Le score de risque

Chaque défaut reçoit des points : **gravité × taille × position**. La multiplication de notes simples s'inspire de l'AMDEC, une méthode industrielle d'analyse des risques, sans la suivre à la lettre.

| Gravité | Note | Raison |
|---|---:|---|
| Pièce qui dépasse | 3 | Elle peut accrocher le racleur, le bloquer et arrêter la fabrication [4] |
| Étalement incomplet | 2 | Une couche de poudre irrégulière rend la fusion instable [3] |
| Débris | 2 | Un gros débris entraîné par le racleur raye la poudre [1b] |
| Traînée du racleur | 1 | Souvent le signe d'une lame usée [4] ; à surveiller, mais marque fine |

| Taille | Note | | Position | Note |
|---|---:|---|---|---:|
| Moins de 10 mm² | 1 | | Dans la poudre, loin des pièces | 1 |
| De 10 à 100 mm² | 2 | | À 2 mm ou moins d'une pièce | 2 |
| 100 mm² ou plus | 3 | | | |

Un défaut vaut donc de 1 à 18 points. Les points de la couche sont additionnés, puis ramenés entre 0 et 100 :

> score = 100 × points ÷ (points + 100)

Ainsi, 100 points donnent un score de 50, et le score ne dépasse jamais 100.

**Exemple, d'après l'annotation de la couche 10.** Elle a un seul défaut : un étalement incomplet de 4 253 mm², loin des pièces. Il vaut 2 × 3 × 1 = 6 points, soit un score de 5,7. La surface anormale est grande (7,9 %), mais aucune pièce n'est touchée : le score et la surface ne disent pas la même chose.

**Les sources ne donnent pas ces notes.** Elles décrivent les conséquences ; l'ordre et les valeurs sont un choix de ce projet. Un ingénieur procédé devrait les ajuster.

### L'ordre des couches dépend-il des poids ?

Peu. Le score a été recalculé, sur les annotations, avec cinq autres jeux de poids défendables, choisis avant de voir les résultats.

| Variante | Accord des rangs | 5 premières couches en commun |
|---|---:|---:|
| Même gravité pour tous les défauts | 0,977 | 4 |
| Traînée plus grave (2) | 0,991 | 4 |
| Étalement incomplet plus grave (3) | 0,998 | 5 |
| Sans tenir compte de la taille | 0,961 | 4 |
| Sans tenir compte de la position | 0,986 | 5 |

L'**accord des rangs** (corrélation de Spearman) vaut 1 si les couches sont dans le même ordre, et 0 s'il n'y a aucun lien.

## Peut-on se fier aux indicateurs du U-Net ?

Les mêmes calculs sont faits sur l'annotation des experts et sur les prédictions de test, puis comparés sur les 20 couches.

| Accord des rangs avec l'annotation | Random Forest | U-Net | U-Net, 95 % des tirages |
|---|---:|---:|---|
| Score de risque | 0,784 | 0,723 | 0,404 à 0,906 |
| Surface anormale | 0,662 | 0,854 | 0,645 à 0,980 |
| Nombre de défauts | 0,632 | 0,790 | 0,575 à 0,935 |
| Plus grand défaut | 0,560 | 0,837 | 0,561 à 0,968 |

![Score de risque par couche](../figures/09_score_risque.png)

- **L'ordre des couches est utile, mais imparfait.** Parmi les 5 couches au score le plus élevé selon l'annotation, le U-Net en place 4 dans ses 5 premières, et la forêt 3.
- **Le U-Net ne bat pas la forêt sur le score de risque.** Son accord est un peu plus faible (0,723 contre 0,784), et l'écart est trop petit pour conclure avec 20 couches. Il est plus proche de l'annotation en valeur : 17 points d'écart moyen, contre 25 pour la forêt.
- **Le U-Net surestime souvent.** Son score est trop haut dans 18 couches sur 20, de 11 points en moyenne sur l'ensemble. La couche 8 en est le pire cas : 37 défauts au lieu de 4, presque tous des débris.
- **La couche 22 est l'erreur la plus dangereuse.** Elle est 7e selon l'annotation, mais 19e selon le U-Net, qui trouve 4 défauts au lieu de 37. Parmi ces 37 défauts, 22 sont des traînées.

**Conséquence pour l'usage** : un score bas ne veut pas dire que la couche est saine. L'outil sert à choisir par où commencer, pas à écarter des couches.

## Limites

- Les couches ne se suivent pas et viennent de pièces différentes : aucune évolution dans le temps n'est tracée.
- Le score additionne les défauts : une couche avec beaucoup de petites anomalies peut dépasser une couche avec une seule grande.
- Aucun lien n'est prouvé entre ce score et la qualité interne de la pièce. Il faudrait le comparer à des contrôles réels, par exemple une tomographie (radiographie en trois dimensions).

## Sources

- **[1b]** et **[3]** : voir la [synthèse du procédé](01_comprendre_lpbf.md#sources).
- **[4]** Massey, C. E., Saldaña, C. J. (2024). *On the Nature of Recoater Damage Powder Spreading Mechanics*. Solid Freeform Fabrication Symposium 2024. [Texte intégral](https://utw10945.utweb.utexas.edu/sites/default/files/2024/103%20On%20the%20Nature%20of%20Recoater%20Damage%20Powder%20Spread.pdf). *Passages utiles lus.*
