"""Les deux méthodes simples : seuillage d'Otsu et Random Forest."""
from itertools import product
from typing import NamedTuple

import cv2
import numpy as np
from sklearn.ensemble import RandomForestClassifier

from donnees import NON_ANNOTE
from mesures import NB_CLASSES
from regles import GRAINE

# ---------- Otsu ----------


class ReglageOtsu(NamedTuple):
    photo: int  # 0 = après fusion, 1 = après étalement
    cote: str  # ce qu'on cherche par rapport à la poudre : "clair", "sombre" ou "les deux"
    flou: int  # lissage avant le seuil, en pixels


REGLAGES_OTSU = [ReglageOtsu(*r) for r in product((0, 1), ("clair", "sombre", "les deux"), (0, 2, 4))]


def otsu(photos: np.ndarray, reglage: ReglageOtsu) -> np.ndarray:
    """1 = défaut. Otsu choisit seul le seuil qui sépare au mieux les pixels en deux familles."""
    image = photos[reglage.photo]
    if reglage.flou:
        image = cv2.GaussianBlur(image, (0, 0), reglage.flou)
    ecart = {"clair": image, "sombre": -image, "les deux": np.abs(image)}[reglage.cote]
    ecart = np.clip(ecart * 255 / 4, 0, 255).astype(np.uint8)  # 4 dépasse la plus grande valeur normalisée
    return cv2.threshold(ecart, 0, 1, cv2.THRESH_BINARY | cv2.THRESH_OTSU)[1]


# ---------- Random Forest ----------

NOMS_INDICES = [f"{nom} ({photo})" for photo in ("après fusion", "après étalement")
                for nom in ("gris", "moyenne 0,2 mm", "moyenne 0,8 mm", "moyenne 3 mm", "rugosité", "ligne horizontale")]


def indices(photos: np.ndarray) -> np.ndarray:
    """12 indices par pixel, soit 6 par photo : (H, L, 12)."""
    couches = []
    for image in photos:
        petit = cv2.resize(image, None, fx=0.125, fy=0.125, interpolation=cv2.INTER_AREA)
        large = cv2.resize(cv2.GaussianBlur(petit, (0, 0), 4), image.shape[::-1], interpolation=cv2.INTER_LINEAR)
        moyenne = cv2.GaussianBlur(image, (0, 0), 4)
        rugosite = np.sqrt(np.maximum(cv2.GaussianBlur(image * image, (0, 0), 4) - moyenne * moyenne, 0))
        # Une traînée est horizontale : la moyenne sur une ligne diffère de celle des lignes voisines.
        ligne = cv2.blur(image, (101, 3)) - cv2.blur(image, (101, 25))
        couches += [image, cv2.GaussianBlur(image, (0, 0), 2), cv2.GaussianBlur(image, (0, 0), 8), large, rugosite, ligne]
    return np.stack(couches, axis=-1)


def echantillon(tableau: np.ndarray, masque: np.ndarray, par_classe: int, hasard: np.random.Generator):
    """Tire au plus `par_classe` pixels de chaque classe : sinon la poudre écraserait tout."""
    choisis = []
    for classe in range(NB_CLASSES):
        endroits = np.flatnonzero(masque == classe)
        choisis.append(hasard.choice(endroits, min(par_classe, len(endroits)), replace=False))
    choisis = np.concatenate(choisis)
    return tableau.reshape(-1, tableau.shape[-1])[choisis], masque.ravel()[choisis]


def creer_foret() -> RandomForestClassifier:
    return RandomForestClassifier(n_estimators=60, max_depth=16, min_samples_leaf=20, n_jobs=-1, random_state=GRAINE)


def frequences(masques: list[np.ndarray]) -> np.ndarray:
    """Part de chaque classe dans les couches d'apprentissage."""
    total = sum(np.bincount(m[m != NON_ANNOTE], minlength=NB_CLASSES) for m in masques)
    return total / total.sum()


def probabilites(foret: RandomForestClassifier, tableau: np.ndarray, paquet: int = 700_000) -> np.ndarray:
    """Probabilité de chaque classe pour chaque pixel, par paquets pour ménager la mémoire."""
    plat = tableau.reshape(-1, tableau.shape[-1])
    resultat = np.zeros((len(plat), NB_CLASSES), np.float32)
    for debut in range(0, len(plat), paquet):
        resultat[debut : debut + paquet][:, foret.classes_] = foret.predict_proba(plat[debut : debut + paquet])
    return resultat.reshape(*tableau.shape[:-1], NB_CLASSES)


PRUDENCES = (0.0, 0.25, 0.5, 0.75, 1.0)


def decider(probas: np.ndarray, freq: np.ndarray, prudence: float) -> np.ndarray:
    """Classe finale. La forêt a appris sur autant de pixels de chaque classe, elle voit donc trop de défauts.

    prudence = 0 : on garde son avis ; 1 : on tient compte de la vraie rareté de chaque classe.
    """
    return (probas * np.maximum(freq, 1e-6).astype(np.float32) ** prudence).argmax(axis=-1).astype(np.uint8)
