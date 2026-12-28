# Comprendre le procédé

![Schéma du procédé et des anomalies](../figures/01_schema_lpbf.png)

## Le procédé

La fusion laser sur lit de poudre (LPBF) répète trois gestes jusqu'à la fin de la pièce : étaler une couche de poudre métallique d'épaisseur choisie, faire fondre au laser la zone voulue, puis descendre le plateau [2].

Le **racleur** est la pièce mobile, souvent une lame, qui étale la poudre. Si la couche n'est pas plane, la fusion devient instable et peut laisser des bosses ou des vides [3].

Une caméra peut prendre deux photos par couche : après la fusion et après l'étalement. La seconde renseigne aussi sur la couche du dessous, car la poudre révèle le relief de ce qui vient d'être fondu [1b].

## Les anomalies visibles

| Anomalie | Ce qu'on voit | Cause |
|---|---|---|
| Saut du racleur (*recoater hopping*) | Lignes répétées, perpendiculaires au déplacement du racleur | Une lame rigide touche une pièce juste sous la poudre |
| Traînée du racleur (*recoater streaking*) | Ligne parallèle au déplacement du racleur | Racleur abîmé, ou qui entraîne un gros débris |
| Étalement incomplet (*incomplete spreading*) | Zone mal recouverte | Pas assez de poudre étalée |
| Débris (*debris*) | Perturbations petites à moyennes | Catégorie large, causes variées |
| Projections (*spatter*) et suie (*soot*) | Particules retombées sur le lit | Matière éjectée pendant la fusion ; ici, « suie » désigne des projections vues à plus faible résolution |
| Surélévation et gonflement (*super-elevation*, *swelling*) | La pièce dépasse de la poudre | Contraintes dues à la chaleur, ou trop d'énergie |

Définitions tirées de [1b]. La source [2] distingue presque les mêmes familles de défauts d'étalement.

## De la surface à l'intérieur de la pièce

Une grosse projection peut gêner l'étalement suivant et laisser un vide. Ce vide peut devenir un pore par manque de fusion, qui réduit la résistance à la fatigue, c'est-à-dire aux efforts répétés [2].

Mais l'image ne montre que la **surface de la couche en cours** [3]. Une anomalie visible est donc une raison de vérifier, pas la preuve d'un défaut interne.

## Conséquences pour ce projet

1. **Ne pas se fier au taux global de pixels justes.** Dans la base d'images décrite par le brevet [1b], pour la machine EOS M290, la poudre sans anomalie représente 83,2 % des pixels, le saut du racleur 1,3 % et le gonflement 0,1 %. Un modèle qui répondrait toujours « poudre » aurait 83,2 % de pixels justes sans trouver un seul défaut. Il faut mesurer chaque classe séparément.
2. **Ne pas tourner les images de 90° à l'entraînement.** Un saut ressemblerait alors à une traînée, puisque seule la direction des lignes les distingue. C'est notre déduction, à confirmer sur les images.
3. **Ne pas supposer que les couches se suivent.** Dans cette même base, les 37 couches de l'EOS M290 viennent de 8 fabrications.

Ces chiffres décrivent la base du brevet, pas les 20 couches utilisées ici, qui seront mesurées à part.

## Sources

- **[1]** Scime, L., Siddel, D., Baird, S., Paquit, V. (2020). *Layer-wise anomaly detection and classification for powder bed additive manufacturing processes: A machine-agnostic algorithm for real-time pixel-wise semantic segmentation*. Additive Manufacturing, 36, 101453. https://doi.org/10.1016/j.addma.2020.101453. L'article associé au jeu de données ; il présente un réseau de neurones qui classe chaque pixel, testé sur six machines. *Seul le [résumé](https://www.ornl.gov/publication/layer-wise-anomaly-detection-and-classification-powder-bed-additive-manufacturing) a été lu à ce stade.*
- **[1b]** Brevet américain [US 11 458 542 B2](https://patents.google.com/patent/US11458542B2/en) (2022), en partie des mêmes auteurs, sur la même méthode. *Passages utiles lus.*
- **[2]** Mostafaei, A. et al. (2022). *Defects and anomalies in powder bed fusion metal additive manufacturing*. Current Opinion in Solid State and Materials Science, 26(2), 100974. https://doi.org/10.1016/j.cossms.2021.100974. *Passages utiles lus dans la [version des auteurs](https://www.osti.gov/pages/servlets/purl/1867813).*
- **[3]** Hou, Z.-J. et al. (2022). *Online Monitoring Technology of Metal Powder Bed Fusion Processes: A Review*. Materials, 15(21), 7598. https://doi.org/10.3390/ma15217598. *Passages utiles lus.*
