# Méthodes simples

Elles donnent le score que le réseau de neurones devra battre. Code : `src/methodes_simples.py` et `src/entrainer_simples.py`. Chiffres : [06_reglage_simples.json](resultats/06_reglage_simples.json).

**Les scores de cette page viennent des couches de réglage.** Les prédictions des couches de test sont enregistrées, mais leurs scores ne seront calculés qu'à l'évaluation finale, pour toutes les méthodes en même temps.

## Seuillage d'Otsu

Otsu cherche seul le seuil qui sépare le mieux les pixels d'une image en deux familles. Il n'apprend rien et ne sait pas nommer un défaut : il répond seulement « défaut » ou « normal ».

18 variantes sont essayées : photo utilisée, zones claires ou sombres, lissage. À chaque tour, la meilleure est choisie sur les couches d'apprentissage.

## Random Forest

Une « forêt » de 60 arbres de décision vote pour la classe de chaque pixel. Chaque pixel est décrit par 12 indices, 6 par photo : son gris, trois moyennes autour de lui (environ 0,2, 0,8 et 3 mm), la rugosité du voisinage et la présence d'une ligne horizontale.

- **Équilibre** : 4 000 pixels au plus par classe et par couche, sinon la poudre écraserait tout.
- **Réglage** : comme la forêt a appris sur des classes équilibrées, elle signale trop de défauts. Un seul paramètre, la « prudence », tient compte de leur vraie rareté. Il est choisi sur les couches de réglage.

## Résultats sur les couches de réglage

| Défaut ou non | Précision | Rappel | F1 |
|---|---:|---:|---:|
| Otsu | 0,058 | 0,231 | 0,092 |
| Random Forest | 0,513 | 0,376 | 0,434 |

| Random Forest, par classe | Précision | Rappel | F1 | IoU |
|---|---:|---:|---:|---:|
| Traînée du racleur | 0,140 | 0,253 | 0,180 | 0,099 |
| Étalement incomplet | 0,286 | 0,216 | 0,246 | 0,140 |
| Pièce qui dépasse | 0,616 | 0,226 | 0,330 | 0,198 |
| Débris | 0,138 | 0,111 | 0,123 | 0,066 |
| **Moyenne des 4 défauts** | | | **0,220** | |
| Suie | 0,523 | 0,854 | 0,649 | 0,480 |

Ces scores sont légèrement optimistes pour la forêt, car sa prudence a été choisie sur ces mêmes couches. Selon le tour, son F1 moyen va de 0,178 à 0,349.

![Méthodes simples](../figures/06_methodes_simples.png)

## Ce qu'on observe

- **Otsu ne convient pas.** Sa précision (5,8 %) est proche de la part des défauts dans les pixels annotés (5,3 %) : il fait à peine mieux que le hasard. Il suppose deux familles de gris, alors que les défauts sont rares et tantôt clairs, tantôt sombres.
- **La forêt voit mieux qu'elle ne nomme.** Sur la couche 21, elle signale les grandes pièces qui dépassent, mais les appelle « étalement incomplet ». À ce tour, elle n'avait jamais vu une aussi grande surface de métal découverte.
- **L'étalement incomplet lui échappe** quand il ressemble à de la poudre un peu plus sombre (couche 15). Elle ne voit qu'à quelques millimètres autour de chaque pixel, or ici c'est la forme de la zone qui compte.
- **Les débris sont confondus** avec la suie ou l'étalement incomplet, car leur aspect change beaucoup d'une couche à l'autre.

Un modèle capable de voir plus large pourrait corriger une partie de ces erreurs. C'est l'hypothèse à tester avec le U-Net.
