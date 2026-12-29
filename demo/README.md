# Couches de la démonstration

Ces 5 couches sur 20 permettent d'ouvrir le tableau de bord sans télécharger le jeu complet. Elles montrent une réussite, mais aussi les principaux échecs.

| Couche | Pourquoi elle est là |
|---:|---|
| 13 | Score de risque le plus haut |
| 15 | Réussite : étalement incomplet bien repéré |
| 17 | Fausses alertes au bord de l'image, trop éclairé |
| 22 | Score bien trop bas : 19 au lieu de 62 selon l'annotation |
| 33 | Traînées fines du racleur manquées |

- `couches/` : les deux photos d'origine et l'annotation des experts, regroupée en 7 classes.
- `predictions/unet/` : la prédiction du modèle qui n'a jamais vu la couche.

Le dossier se refait avec `python src/preparer_demo.py`.

## Origine et droits

Photos et annotations : Scime, L., Paquit, V., Joslin, C., Richardson, D., Goldsby, D., Lowe, L. *Layer-wise Imaging Dataset from Powder Bed Additive Manufacturing Processes for Machine Learning Applications (Peregrine v2021-03)*. Oak Ridge National Laboratory. https://doi.org/10.13139/ORNLNCCS/1779073

Ces images appartiennent à leurs auteurs. Aucune licence n'a été trouvée sur les pages officielles consultées. Elles sont montrées ici sans but commercial, et seront retirées si les auteurs le demandent. Pour un autre usage, adressez-vous à Oak Ridge National Laboratory.

Projet personnel, sans lien officiel avec Oak Ridge National Laboratory.
