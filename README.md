# Détection de défauts couche par couche sur images de lit de poudre (LPBF)

[![Tests](https://github.com/Imranch4/lpbf-defect-detection/actions/workflows/tests.yml/badge.svg)](https://github.com/Imranch4/lpbf-defect-detection/actions/workflows/tests.yml)

**Un réseau de neurones léger repère-t-il les anomalies d'un lit de poudre mieux qu'une méthode simple, et avec combien de fausses alertes par couche ?**

En fusion laser sur lit de poudre (LPBF), une pièce métallique se construit couche après couche : la machine étale une fine couche de poudre, puis un laser la fait fondre aux bons endroits. Une caméra photographie chaque couche. Le projet analyse ces images pour aider un ingénieur procédé à choisir les couches à vérifier.

## Avancement

- [x] 0. Préparation ([détails](docs/00_preparation.md))
- [x] 1. Comprendre le procédé ([synthèse](docs/01_comprendre_lpbf.md))
- [x] 2. Explorer les données ([résultats](docs/02_exploration.md))
- [x] 3. Cahier des charges ([règles](docs/03_cahier_des_charges.md))
- [x] 4. Prétraitement ([choix](docs/04_preparation.md))
- [x] 5. Validation croisée par couche ([répartition](docs/05_validation.md))
- [x] 6. Méthodes simples ([résultats provisoires](docs/06_methodes_simples.md))
- [x] 7. U-Net léger ([résultats provisoires](docs/07_unet.md))
- [x] 8. Évaluation finale ([résultats](docs/08_evaluation.md))
- [x] 9. Indicateurs par couche ([définitions et résultats](docs/09_indicateurs.md))
- [x] 10. Tableau de bord ([mode d'emploi](docs/10_tableau_de_bord.md))
- [ ] 11. Documentation

## Installation (Windows)

```powershell
py -3.13 -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt -r requirements-unet.txt
.venv\Scripts\python src\verifier_poste.py
.venv\Scripts\python -m pytest -q
```

Les images se téléchargent à part : voir [data/README.md](data/README.md).

Une fois les images et les prédictions préparées, le tableau de bord s'ouvre avec :

```powershell
.venv\Scripts\python -m streamlit run src\tableau_de_bord.py
```

![Tableau de bord](figures/10_tableau_de_bord.png)

Projet personnel, sans lien officiel avec Oak Ridge National Laboratory, qui a produit les données.
