"""Lecture des 20 couches laser (LPBF) du jeu de données Peregrine v2021-03."""
from pathlib import Path
from typing import NamedTuple

import cv2
import numpy as np

RACINE = Path(__file__).resolve().parent.parent
DOSSIER_LASER = RACINE / "data" / "raw" / "Peregrine Dataset v2021-03" / "Laser Powder Bed Fusion"

# Numéros et sens des classes : readme.pdf fourni avec les données.
NON_ANNOTE = -1
CLASSES = {
    0: "Poudre sans anomalie",
    1: "Pièce sans anomalie",
    2: "Saut du racleur",
    3: "Traînée du racleur",
    4: "Étalement incomplet",
    5: "Gonflement",
    6: "Débris",
    7: "Surélévation",
    8: "Suie",
}
PIECE, ANOMALIES = 1, (2, 3, 4, 5, 6, 7, 8)

# Couches qui montrent les mêmes pièces aux mêmes endroits. Elles se ressemblent trop
# pour que l'une serve à entraîner et l'autre à tester : un groupe ne se sépare jamais.
# Établi par superposition des pièces (src/explorer.py) puis contrôlé à l'œil.
GROUPES = ((4,), (6,), (7, 8), (10, 11), (12, 13), (14,), (15, 16), (17,), (18,), (19,), (20, 21, 22), (33,), (161,), (216,))
GROUPE_DE = {couche: i for i, groupe in enumerate(GROUPES) for couche in groupe}


class Couche(NamedTuple):
    numero: int
    images: np.ndarray  # (2, hauteur, largeur) : 0 = après fusion, 1 = après étalement
    masque: np.ndarray  # (hauteur, largeur) : une classe par pixel, ou -1


def lister_couches(dossier: Path = DOSSIER_LASER) -> list[int]:
    return sorted(int(f.stem) for f in (dossier / "annotations").glob("*.npy"))


def lire_couche(numero: int, dossier: Path = DOSSIER_LASER) -> Couche:
    """Lit les deux photos et l'annotation d'une couche, et vérifie qu'elles vont ensemble."""
    nom = f"{numero:07d}"
    images = []
    for photo in "01":
        chemin = dossier / "data" / "visible" / photo / f"{nom}.tif"
        # imdecode plutôt que imread : imread échoue sous Windows si le chemin a des accents.
        image = cv2.imdecode(np.fromfile(chemin, np.uint8), cv2.IMREAD_GRAYSCALE)
        if image is None:
            raise ValueError(f"Image illisible : {chemin.name}")
        images.append(image)

    # allow_pickle=False : un fichier .npy téléchargé ne doit pas pouvoir lancer du code.
    masque = np.load(dossier / "annotations" / f"{nom}.npy", allow_pickle=False)
    if not (images[0].shape == images[1].shape == masque.shape):
        raise ValueError(f"Couche {numero} : tailles différentes entre les photos et l'annotation")
    if masque.min() < NON_ANNOTE or masque.max() > max(CLASSES):
        raise ValueError(f"Couche {numero} : classe inconnue dans l'annotation")
    # Les fichiers sont tantôt en int8, tantôt en int32 : on unifie.
    return Couche(numero, np.stack(images), masque.astype(np.int8))
