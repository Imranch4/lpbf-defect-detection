# Détection de défauts couche par couche sur images de lit de poudre (LPBF)

[![Tests](https://github.com/Imranch4/lpbf-defect-detection/actions/workflows/tests.yml/badge.svg)](https://github.com/Imranch4/lpbf-defect-detection/actions/workflows/tests.yml) · [**Démo en ligne**](https://lpbf-defect-detection.streamlit.app/) · [**Rapport de 4 pages (PDF)**](docs/rapport.pdf)

**Un réseau de neurones léger repère-t-il les anomalies d'un lit de poudre mieux qu'une méthode simple, et avec combien de fausses alertes par couche ?**

En fusion laser sur lit de poudre (LPBF), une pièce métallique se construit couche après couche : la machine étale une fine couche de poudre, puis un laser la fait fondre aux bons endroits. Une caméra photographie chaque couche. Ce projet analyse ces photos pour aider un ingénieur procédé à choisir les zones à vérifier.

[![Tableau de bord](figures/10_tableau_de_bord.png)](https://lpbf-defect-detection.streamlit.app/)

La [démo](https://lpbf-defect-detection.streamlit.app/) contient 5 couches sur 20, dont plusieurs échecs du modèle. Après 12 heures sans visite, elle s'endort : il suffit de cliquer pour la réveiller.

## Le résultat

**En moyenne oui, mais l'avantage n'est pas assez solide pour le seuil fixé au départ.** Mesuré sur 20 couches, chacune analysée par un modèle qui ne l'avait jamais vue :

| | Seuil d'Otsu | Random Forest | U-Net léger |
|---|---:|---:|---:|
| F1 moyen des 4 défauts | – | 0,262 | **0,447** |
| Défauts trouvés, sur 525 | 306 | **399** | 383 |
| Fausses alertes par couche (médiane) | 33,5 | 39 | **11** |
| Temps par couche, sur un PC portable | 0,4 s | 36,5 s | 49,3 s |

Le F1 est une note de 0 à 1 qui baisse quand on manque des défauts ou qu'on en signale de faux.

Les objectifs ont été [écrits avant l'entraînement](docs/03_cahier_des_charges.md), et trois ne sont pas atteints :

| Objectif pour le U-Net | Résultat | Atteint ? |
|---|---|---|
| F1 moyen : au moins 0,05 de plus que la forêt | + 0,186 | Oui |
| Avantage présent dans 95 % des tirages au sort | 92,8 % | **Non** |
| Au moins 70 % des défauts trouvés | 73,0 % | Oui |
| 5 fausses alertes par couche au plus (médiane) | 11 | **Non** |
| 1 % de la surface signalée à tort au plus | 1,38 % | **Non** |
| 60 secondes par couche au plus | 49,3 s | Oui, sur secteur (77,8 s sur batterie) |

## Ce qu'on a appris

![Trois exemples](figures/11_exemples.png)

- **Voir large aide.** Sur l'étalement incomplet, une grande zone à peine plus sombre que la poudre, le U-Net obtient 0,790 contre 0,314 pour la forêt.
- **L'éclairage trompe le modèle.** La bande de 1,5 cm le long des bords couvre 24,1 % de la surface, mais 57,9 % de celle signalée à tort.
- **Les traînées fines lui échappent.** Il en trouve 13 sur 92, la forêt 58.
- **L'avantage dépend d'un seul groupe de couches.** Sans les couches 20, 21 et 22, l'avance du U-Net tombe de 0,186 à 0,039.

Le détail : [évaluation et analyse de 20 erreurs](docs/08_evaluation.md).

## Comment ça marche

```mermaid
flowchart LR
  P["2 photos par couche<br/>après fusion, après étalement"] --> N["Normalisation<br/>poudre ramenée à 0"]
  N --> O["Otsu"]
  N --> F["Random Forest<br/>12 indices par pixel"]
  N --> U["U-Net léger<br/>1,9 million de paramètres"]
  O --> E["Évaluation<br/>sur couches jamais vues"]
  F --> E
  U --> E
  U --> I["Indicateurs<br/>et score de risque"] --> T["Tableau de bord<br/>l'humain décide"]
```

1. **Les règles d'abord.** Classes, définition d'un défaut, mesures et objectifs sont fixés avant d'entraîner.
2. **Aucune fuite entre apprentissage et test.** Les couches qui montrent les mêmes pièces restent toujours dans la même partie : [validation croisée en 5 tours](docs/05_validation.md).
3. **Les scores de test ne sont calculés qu'une fois**, à la fin, pour les trois méthodes en même temps.
4. **Le score de risque est un indicateur construit**, avec des [poids expliqués](docs/09_indicateurs.md). Ce n'est pas une probabilité de défaut.

**Outils :** Python, OpenCV, PyTorch, scikit-learn, pandas, Streamlit, pytest, GitHub Actions, Google Colab (carte graphique gratuite pour l'entraînement).

## Les limites

- **Peu de données :** 20 couches, 14 groupes de pièces, une seule machine et un seul acier. Rien ne dit que cela marche ailleurs.
- **Aucune couche sans défaut :** on ne sait pas ce que donnerait l'outil sur une couche saine.
- **Une classe absente et une classe rare :** le saut du racleur n'a aucun exemple, et l'étalement incomplet n'en compte que 13.
- **Un score bas ne veut pas dire que la couche est saine :** la couche 22 obtient 19 au lieu de 62.
- **Annotations :** faites par des experts, mais leur accord n'est pas mesuré. La suie et les débris se ressemblent.
- **Pas d'évolution dans le temps :** les couches ne se suivent pas.
- **Aucun lien prouvé** entre ces images de surface et la qualité interne de la pièce.

## Relancer le projet (Windows)

Il faut Python 3.13. Le tableau de bord s'ouvre tout de suite avec [5 couches de démonstration](demo/README.md) :

```powershell
py -3.13 -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
.venv\Scripts\python -m streamlit run src\tableau_de_bord.py
```

Pour tout refaire, il faut télécharger les 20 couches ([mode d'emploi](data/README.md)), puis lancer :

```powershell
.venv\Scripts\python -m pip install -r requirements-unet.txt
.venv\Scripts\python -m pytest -q                      # tests
.venv\Scripts\python src\preparer.py                    # normalise les 20 couches
.venv\Scripts\python src\entrainer_simples.py regler    # Otsu et Random Forest
.venv\Scripts\python src\entrainer_simples.py predire
```

Le U-Net s'entraîne sur Google Colab : suivre [ces trois étapes](docs/07_unet.md#refaire-lentraînement), puis ranger ses prédictions dans `data/processed/predictions/unet/` et ses modèles dans `models/`. Ensuite :

```powershell
.venv\Scripts\python src\evaluer.py mesurer             # compare aux annotations
.venv\Scripts\python src\evaluer.py resumer             # scores et objectifs
.venv\Scripts\python src\indicateurs.py                 # score de risque
.venv\Scripts\python -m streamlit run src\tableau_de_bord.py
```

## La documentation

[Préparation](docs/00_preparation.md) · [Procédé LPBF](docs/01_comprendre_lpbf.md) · [Données](docs/02_exploration.md) · [Règles](docs/03_cahier_des_charges.md) · [Images](docs/04_preparation.md) · [Validation](docs/05_validation.md) · [Méthodes simples](docs/06_methodes_simples.md) · [U-Net](docs/07_unet.md) · [Évaluation](docs/08_evaluation.md) · [Indicateurs](docs/09_indicateurs.md) · [Tableau de bord](docs/10_tableau_de_bord.md) · [Rapport](docs/rapport.pdf)

## Données et mentions

Images et annotations : Scime, L., Paquit, V., Joslin, C., Richardson, D., Goldsby, D., Lowe, L. *Layer-wise Imaging Dataset from Powder Bed Additive Manufacturing Processes for Machine Learning Applications (Peregrine v2021-03)*. Oak Ridge National Laboratory. https://doi.org/10.13139/ORNLNCCS/1779073

Projet personnel, **sans lien officiel** avec Oak Ridge National Laboratory.
