"""Ce que le tableau de bord montre : couche chargée, images colorées, zones numérotées."""
import math
import os
from pathlib import Path
from typing import NamedTuple

import cv2
import numpy as np

from donnees import NON_ANNOTE, RACINE
from indicateurs import Zone, indicateurs, lister_zones, points
from preparer import lire_prete
from preparer_demo import DEMO
from regles import CLASSES_MODELE, PART_JUSTE_MIN, juger

# Une couleur par classe signalée ; la poudre et la pièce gardent leur gris.
COULEURS = {2: "#257de0", 3: "#f2a600", 4: "#ec4647", 5: "#191919", 6: "#008a17"}
OPACITE = 0.7
ROSE, VIOLET = (222, 30, 170), (125, 60, 190)  # cadres : zone choisie, autres zones
COTE_ECRAN = 1000  # hauteur en pixels d'une couche affichée en entier
COTE_ZONE_MIN = 260  # une petite zone est montrée avec son voisinage


class CoucheAffichee(NamedTuple):
    photos: np.ndarray  # (2, H, L) en gris 0-255, contraste renforcé
    vrai: np.ndarray
    predit: np.ndarray
    zones: list[Zone]  # de la plus à la moins prioritaire
    verdicts: list[str]  # selon l'annotation, dans le même ordre
    bilan_unet: dict
    bilan_annotation: dict
    trouves: int
    a_trouver: int


def dossier_donnees() -> Path:
    """data/processed si les couches y sont, sinon les 5 couches de demo/. La variable LPBF_DONNEES passe avant."""
    if "LPBF_DONNEES" in os.environ:
        return Path(os.environ["LPBF_DONNEES"])
    completes = RACINE / "data" / "processed"
    return completes if any(completes.glob("predictions/unet/*.npz")) else DEMO


def couches_disponibles() -> list[int]:
    """Couches qui ont à la fois leurs photos et leur prédiction."""
    base = dossier_donnees()
    pretes, predites = ({int(f.stem) for f in (base / d).glob("*.npz")} for d in ("couches", "predictions/unet"))
    return sorted(pretes & predites)


def charger_couche(numero: int) -> CoucheAffichee:
    base = dossier_donnees()
    normales, vrai = lire_prete(numero, base / "couches")
    with np.load(base / "predictions" / "unet" / f"{numero:04d}.npz", allow_pickle=False) as f:
        predit = f["masque"].astype(np.int8)
    predit[vrai == NON_ANNOTE] = NON_ANNOTE  # comme dans les indicateurs : zone non annotée, zone non jugée
    zones = lister_zones(predit)
    j = juger(vrai, predit)
    return CoucheAffichee(
        photos=(np.clip((normales + 3) / 6.2, 0, 1) * 255).astype(np.uint8), vrai=vrai, predit=predit, zones=zones,
        verdicts=["Juste" if j.part_juste[z.numero - 1] >= PART_JUSTE_MIN else "Fausse alerte" for z in zones],
        bilan_unet=indicateurs(predit, zones), bilan_annotation=indicateurs(vrai),
        trouves=int(j.trouves.sum()), a_trouver=len(j.trouves),
    )


def rvb(couleur: str) -> np.ndarray:
    return np.array([int(couleur[i : i + 2], 16) for i in (1, 3, 5)], np.float32)


def colorer(photo: np.ndarray, masque: np.ndarray | None = None, classes: tuple[int, ...] = tuple(COULEURS)) -> np.ndarray:
    """Photo en couleurs, avec les classes choisies par-dessus. La zone non annotée est assombrie."""
    image = np.repeat(photo[..., None], 3, axis=2)
    if masque is None:
        return image
    for classe in classes:
        ici = masque == classe
        image[ici] = (1 - OPACITE) * image[ici] + OPACITE * rvb(COULEURS[classe])
    image[masque == NON_ANNOTE] //= 3
    return image


def reduire(image: np.ndarray, cote: int = COTE_ECRAN) -> np.ndarray:
    """Couche entière, réduite pour l'écran."""
    return cv2.resize(image, (round(image.shape[1] * cote / image.shape[0]), cote), interpolation=cv2.INTER_AREA)


def encadrer(petite: np.ndarray, hauteur: int, zones: list[Zone], choisie: int | None = None) -> np.ndarray:
    """Encadre les zones sur une image réduite et les numérote à partir de 1. `hauteur` : celle de la couche d'origine."""
    image, echelle = petite.copy(), petite.shape[0] / hauteur
    # La zone choisie est dessinée en dernier, pour rester visible si plusieurs se touchent.
    for i in sorted(range(len(zones)), key=lambda i: i == choisie):
        haut, bas, gauche, droite = (round(v * echelle) for v in zones[i].cadre)
        couleur = ROSE if i == choisie else VIOLET
        cv2.rectangle(image, (gauche - 5, haut - 5), (droite + 5, bas + 5), couleur, 5 if i == choisie else 3)
        texte = str(i + 1)
        (large, haute), _ = cv2.getTextSize(texte, cv2.FONT_HERSHEY_SIMPLEX, 1.2, 3)
        # L'étiquette reste dans l'image, même pour une zone collée au bord.
        x = min(max(gauche - 5, 0), image.shape[1] - large - 12)
        y = haut - 7 if haut - haute - 20 >= 0 else min(bas + haute + 20, image.shape[0] - 2)
        cv2.rectangle(image, (x, y - haute - 12), (x + large + 12, y), couleur, -1)
        cv2.putText(image, texte, (x + 6, y - 6), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (255, 255, 255), 3, cv2.LINE_AA)
    return image


def fenetre(zone: Zone, forme: tuple[int, int]) -> tuple[slice, slice]:
    """Carré un peu plus grand que la zone, centré sur elle, qui reste dans l'image."""
    haut, bas, gauche, droite = zone.cadre
    cote = min(max(COTE_ZONE_MIN, int(1.3 * max(bas - haut, droite - gauche))), *forme)
    y, x = (int(np.clip((a + b - cote) // 2, 0, t - cote)) for a, b, t in ((haut, bas, forme[0]), (gauche, droite, forme[1])))
    return np.s_[y : y + cote, x : x + cote]


def vue_zone(photo: np.ndarray, masque: np.ndarray | None, zone: Zone, classes: tuple[int, ...] = tuple(COULEURS), cote: int = 520) -> np.ndarray:
    """Gros plan, avec le cadre de la zone."""
    ici = fenetre(zone, photo.shape)
    image = colorer(photo[ici], None if masque is None else masque[ici], classes)
    echelle = cote / image.shape[0]
    image = cv2.resize(image, (cote, cote), interpolation=cv2.INTER_NEAREST if echelle > 1 else cv2.INTER_AREA)
    haut, bas, gauche, droite = zone.cadre
    y, x = ici[0].start, ici[1].start
    cv2.rectangle(image, (round((gauche - x) * echelle) - 3, round((haut - y) * echelle) - 3), (round((droite - x) * echelle) + 3, round((bas - y) * echelle) + 3), ROSE, 2)
    return image


def arrondir(valeur: float, decimales: int = 1) -> float:
    """Arrondi habituel : 396,45 donne 396,5 (la fonction round de Python donne 396,4)."""
    return math.floor(valeur * 10**decimales + 0.5) / 10**decimales


def decrire_zone(zone: Zone) -> dict:
    """Une ligne lisible par un humain. Positions en cm depuis le coin haut gauche de l'image."""
    haut, bas, gauche, droite = zone.cadre
    return {
        "Type": CLASSES_MODELE[zone.classe], "Surface (mm²)": arrondir(zone.surface_mm2), "Points": points(zone),
        "Près d'une pièce": "Oui" if zone.pres_d_une_piece else "Non",
        "Depuis la gauche (cm)": round((gauche + droite) / 200, 1), "Depuis le haut (cm)": round((haut + bas) / 200, 1),
    }
