# Explorer les données

Mesures faites sur les 20 couches laser par `src/explorer.py`. Les chiffres complets sont dans [02_exploration.json](resultats/02_exploration.json).

## Ce que contiennent les fichiers

| Question | Réponse |
|---|---|
| Machine et matériau | ConceptLaser M2, poudre d'acier inoxydable 316L, caméra d'origine de 5 mégapixels [1] |
| Photos | Deux par couche, en niveaux de gris : après la fusion et après l'étalement |
| Annotations | Une classe par pixel, fichiers `.npy` ; `-1` signifie « non annoté » |
| Taille | 2 325 × 2 325 pixels, sauf la couche 161 : 2 174 × 2 174 |
| Annotation incomplète | Couche 216 : 47,7 % des pixels ne sont pas annotés |
| Taille réelle d'un pixel | Non indiquée ; estimée à environ 0,1 mm dans le [cahier des charges](03_cahier_des_charges.md) |
| Licence | Aucune indiquée, ni sur la page officielle ni dans le mode d'emploi |

![Annotations des 20 couches](../figures/02_annotations.png)

## Les couches se suivent-elles ?

**Non.** Les données viennent de plusieurs fabrications [1], et le numéro de fichier ne dit pas laquelle.

En superposant les pièces, on trouve **14 groupes** : cinq groupes de couches montrent les mêmes pièces (7-8, 10-11, 12-13, 15-16 et 20-21-22) et neuf couches sont seules. Même dans un groupe, rien ne prouve que les couches soient consécutives.

Aucune évolution dans le temps ne sera donc tracée.

## Les classes

| Classe | Part des pixels annotés | Couches | Groupes | Part venant d'un seul groupe |
|---|---:|---:|---:|---:|
| Poudre sans anomalie | 77,68 % | 20 | 14 | 12,3 % |
| Pièce sans anomalie | 13,31 % | 20 | 14 | 31,0 % |
| Suie | 3,69 % | 20 | 14 | 22,5 % |
| Étalement incomplet | 3,55 % | 9 | 9 | 25,6 % |
| Surélévation | 0,92 % | 6 | 6 | **88,3 %** |
| Débris | 0,47 % | 8 | 7 | 64,7 % |
| Traînée du racleur | 0,25 % | 15 | 12 | 44,5 % |
| Gonflement | 0,14 % | 20 | 14 | 47,9 % |
| Saut du racleur | **0 %** | 0 | 0 | – |

![Part de chaque anomalie par couche](../figures/02_presence_anomalies.png)

## À quoi ressemblent les anomalies

![Quatre zones agrandies](../figures/02_zooms.png)

- **Les deux photos sont nécessaires.** Après l'étalement, la poudre cache les pièces : leur gris moyen passe de 150,0 à 97,5, presque celui de la poudre (97,3). Ce qui dépasse reste clair : 144,6 pour le gonflement, 135,7 pour la surélévation.
- **L'étalement incomplet a presque le gris de la poudre** (93,9 contre 96,2 après la fusion). Un simple seuil de luminosité ne devrait pas suffire ; la forme et la position comptent.
- **Les traînées sont très fines** : les longues traînées, de plus de 200 pixels, ont une hauteur médiane de 5 pixels. Réduire les images les effacerait.
- **Beaucoup de taches sont minuscules** : 67 % des taches de gonflement font moins de 10 pixels.
- **Un débris qui bouge entre les deux photos est annoté aux deux endroits.** Une annotation ne correspond donc pas toujours à une seule photo.

## Conséquences pour le cahier des charges

1. Le saut du racleur ne peut être ni appris ni évalué : aucun exemple.
2. Le score de la surélévation dépendra surtout de la couche 21. Il faudra le dire, ou regrouper cette classe avec une autre.
3. La validation doit séparer les 14 groupes, pas seulement les 20 couches.
4. Les pixels non annotés doivent être ignorés, à l'entraînement comme à l'évaluation.
5. Il faut fixer une taille minimale pour compter un défaut.

Cette exploration regarde toutes les couches pour décrire les données. Aucun réglage de modèle n'en est tiré.

## Source

**[1]** Mode d'emploi (`readme.pdf`) du jeu de données Peregrine v2021-03, Oak Ridge National Laboratory. https://doi.org/10.13139/ORNLNCCS/1779073
