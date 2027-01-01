# Périmètre et suite

Ce que le projet couvre, comment lire ses résultats, et ce qui vient ensuite.

## Ce que le projet couvre

- **20 couches et 14 groupes de pièces**, avec une seule machine et un seul acier. Une autre machine demanderait de nouveaux essais.
- **La surface des couches.** Le lien avec la qualité interne de la pièce n'est pas étudié.
- **Des couches indépendantes** : elles ne se suivent pas, donc aucune évolution dans le temps n'est tracée.

## Comment lire les résultats

| Sujet | À savoir |
|---|---|
| Couches saines | Chaque couche contient au moins un défaut. Les fausses alertes sur une couche saine ne sont donc pas mesurées. |
| Classes rares | L'étalement incomplet compte 13 défauts : son bon score reste fragile. Le saut du racleur n'a aucun exemple. |
| Avance du U-Net | Elle dépend surtout des couches 20, 21 et 22 ([détail](08_evaluation.md)). Un seul entraînement a été fait par tour : la part du hasard n'est pas mesurée. |
| Annotations | Elles sont faites par des experts, sans mesure de leur accord. La suie et les débris se ressemblent. |
| Score de risque | C'est un indicateur construit, pas une probabilité. Un score bas ne veut pas dire que la couche est saine : la couche 22 obtient 19 au lieu de 62. Beaucoup de petites anomalies peuvent peser plus qu'une grande. |
| Démonstration | Elle contient 5 couches. Le jeu de données n'indique pas de licence : les images seront retirées si leurs auteurs le demandent. Les décisions ne sont pas enregistrées : il faut télécharger le tableau avant de fermer la page. |

## La suite

1. Ajouter des couches, dont des couches sans défaut.
2. Corriger l'éclairage des bords, où se trouve plus de la moitié de la surface signalée à tort.
3. Comparer le score de risque à des contrôles réels, comme une tomographie (radiographie en trois dimensions).
