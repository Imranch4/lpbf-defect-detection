# Préparer les images

Code : `src/preparer.py`. Chiffres : [04_preparation.json](resultats/04_preparation.json).

![Normalisation et découpage](../figures/04_preparation.png)

À droite, les points marquent le centre des carrés, et le cadre montre la taille de l'un d'eux.

## Les choix

| Étape | Choix | Raison |
|---|---|---|
| Photos | Les deux photos d'une couche sont empilées et utilisées ensemble | La seconde montre ce qui dépasse de la poudre |
| Normalisation | La poudre est mise à 0 dans chaque photo | Son gris varie de 81 à 106 selon les couches |
| Contraste | Petits écarts étirés, grands écarts comprimés (fonction arcsinus hyperbolique) | Certaines anomalies ne diffèrent de la poudre que de quelques niveaux de gris |
| Recadrage | Aucun | Aucune ligne ni colonne vide au bord des photos |
| Découpage | Carrés de 512 pixels (environ 5 cm), qui se recouvrent au moins de moitié | Le modèle voit le contexte autour d'un défaut |
| Recollage | Moyenne, avec plus de poids au centre de chaque carré | Au bord d'un carré, le modèle voit moins de contexte |

On obtient **1 603 carrés** pour les 20 couches.

| Défaut | Carrés qui en contiennent |
|---|---:|
| Pièce qui dépasse | 1 233 |
| Traînée du racleur | 435 |
| Débris | 380 |
| Étalement incomplet | 140 |

## Trouver le gris de la poudre

On prend le gris **le plus fréquent** de la photo, car la poudre domine toujours. La médiane se trompe quand les pièces sont grandes : sur la photo après fusion de la couche 21, elle donne 98, alors que le gris le plus fréquent est 90.

Cette méthode suppose que le métal est granuleux. Une sécurité arrête le programme si les deux photos d'une couche donnent des gris de poudre différents de plus de 20 %. L'écart le plus grand est de 8,6 % (couche 20).

## Ce qui protège l'évaluation

Chaque photo est normalisée **seule**. Aucune moyenne n'est calculée sur l'ensemble des couches, donc une couche de test n'influence pas les couches d'entraînement. Aucun essai sur les annotations n'a servi à choisir la normalisation. Un seul constat vient de l'[exploration](02_exploration.md) : certaines anomalies sont très peu contrastées.

## Ce qui n'est pas corrigé

L'éclairage varie légèrement à l'intérieur d'une photo. On ne le corrige pas : l'étalement incomplet est lui aussi une grande zone un peu différente, et une correction risquerait de l'effacer.

## Contrôle

Découper puis recoller une vraie couche redonne la même image, à moins de 0,000001 près.
