"""Règles du cahier des charges, fixées avant tout entraînement (docs/03_cahier_des_charges.md).

Modifier une valeur ici change les résultats : toute modification doit être écrite et
expliquée dans la section « Modifications » du cahier des charges.
"""
from typing import NamedTuple

import cv2
import numpy as np

from donnees import NON_ANNOTE

# --- Classes données au modèle ---
CLASSES_MODELE = {
    0: "Poudre",
    1: "Pièce",
    2: "Traînée du racleur",
    3: "Étalement incomplet",
    4: "Pièce qui dépasse",
    5: "Débris",
    6: "Suie",
}
# Classe d'origine -> classe du modèle. Gonflement (5) et surélévation (7) sont réunis.
# Le saut du racleur (2) n'a aucun exemple : il est absent, et sa présence serait une erreur.
CORRESPONDANCE = {NON_ANNOTE: NON_ANNOTE, 0: 0, 1: 1, 3: 2, 4: 3, 5: 4, 6: 5, 7: 4, 8: 6}
DEFAUTS = (2, 3, 4, 5)  # classes qui déclenchent une alerte ; la suie est mesurée à part

# --- Définition d'un défaut (1 pixel = environ 0,1 mm) ---
ECART_MAX_PX = 20  # deux taches de même classe séparées de 20 px ou moins = un seul défaut
SURFACE_MIN_PX = 100  # environ 1 mm² ; plus petit, on ne compte pas de défaut

# --- Comparaison entre annotation et prédiction ---
PART_TROUVEE_MIN = 0.20  # un défaut est trouvé si 20 % de ses pixels sont signalés
TOLERANCE_PX = 5  # imprécision acceptée au bord des annotations
PART_JUSTE_MIN = 0.20  # une alerte est juste si 20 % de ses pixels touchent un vrai défaut

GRAINE = 42


class Defauts(NamedTuple):
    etiquettes: np.ndarray  # image : 0 = rien, i = pixels du défaut numéro i
    classes: np.ndarray  # classe du défaut i, en position i - 1
    surfaces: np.ndarray  # surface en pixels du défaut i, en position i - 1


class Bilan(NamedTuple):
    defauts: int
    trouves: int
    bien_nommes: int
    alertes: int
    fausses_alertes: int
    surface_fausse_alerte: float  # part des pixels annotés signalés à tort


def regrouper(masque: np.ndarray) -> np.ndarray:
    """Passe des 9 classes d'origine aux 7 classes du modèle."""
    inconnues = set(np.unique(masque).tolist()) - set(CORRESPONDANCE)
    if inconnues:
        raise ValueError(f"Classes non prévues par le cahier des charges : {inconnues}")
    table = np.zeros(10, np.int8)
    for origine, modele in CORRESPONDANCE.items():
        table[origine + 1] = modele
    return table[masque.astype(int) + 1]


def _agrandir(binaire: np.ndarray, rayon: int) -> np.ndarray:
    disque = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * rayon + 1, 2 * rayon + 1))
    return cv2.dilate(binaire.astype(np.uint8), disque)


def trouver_defauts(masque: np.ndarray, surface_min: int = SURFACE_MIN_PX) -> Defauts:
    """Transforme un masque (classes du modèle) en liste de défauts."""
    etiquettes = np.zeros(masque.shape, np.int32)
    classes, surfaces = [], []
    for classe in DEFAUTS:
        presents = masque == classe
        if not presents.any():
            continue
        # On agrandit pour réunir les taches proches, mais on ne mesure que les vrais pixels.
        _, zones = cv2.connectedComponents(_agrandir(presents, ECART_MAX_PX // 2), connectivity=8)
        zones[~presents] = 0
        tailles = np.bincount(zones.ravel())
        tailles[0] = 0
        gardees = np.flatnonzero(tailles >= surface_min)
        numeros = np.zeros(len(tailles), np.int32)
        numeros[gardees] = np.arange(len(gardees)) + len(classes) + 1
        etiquettes += numeros[zones]
        classes += [classe] * len(gardees)
        surfaces += tailles[gardees].tolist()
    return Defauts(etiquettes, np.array(classes, int), np.array(surfaces, int))


def _part_par_defaut(defauts: Defauts, condition: np.ndarray) -> np.ndarray:
    """Pour chaque défaut, part de ses pixels où la condition est vraie."""
    touches = np.bincount(defauts.etiquettes[condition], minlength=len(defauts.classes) + 1)[1:]
    return touches / np.maximum(defauts.surfaces, 1)


class Jugement(NamedTuple):
    reels: Defauts
    signales: Defauts
    part_trouvee: np.ndarray  # pour chaque vrai défaut, part de ses pixels signalés
    part_bien_nommee: np.ndarray  # idem, avec la bonne classe
    part_juste: np.ndarray  # pour chaque alerte, part de ses pixels proches d'un vrai défaut
    jugeables: np.ndarray  # fausse si l'alerte est surtout hors de la zone annotée
    surface_fausse_alerte: float

    @property
    def trouves(self) -> np.ndarray:
        return self.part_trouvee >= PART_TROUVEE_MIN

    @property
    def bien_nommes(self) -> np.ndarray:
        return self.part_bien_nommee >= PART_TROUVEE_MIN

    @property
    def fausses(self) -> np.ndarray:
        return (self.part_juste < PART_JUSTE_MIN) & self.jugeables


def juger(vrai: np.ndarray, predit: np.ndarray, surface_min: int = SURFACE_MIN_PX) -> Jugement:
    """Compare défaut par défaut et alerte par alerte."""
    annotes = vrai != NON_ANNOTE
    reels, signales = trouver_defauts(vrai, surface_min), trouver_defauts(predit, surface_min)
    vrai_defaut, predit_defaut = np.isin(vrai, DEFAUTS), np.isin(predit, DEFAUTS)
    proche = _agrandir(vrai_defaut, TOLERANCE_PX).astype(bool)
    return Jugement(
        reels, signales,
        part_trouvee=_part_par_defaut(reels, predit_defaut),
        part_bien_nommee=_part_par_defaut(reels, vrai == predit),
        part_juste=_part_par_defaut(signales, proche),
        # Une alerte placée surtout hors de la zone annotée ne peut être jugée : on l'ignore.
        jugeables=_part_par_defaut(signales, annotes) >= 0.5,
        surface_fausse_alerte=float((predit_defaut & annotes & ~proche).sum() / max(1, annotes.sum())),
    )


def comparer(vrai: np.ndarray, predit: np.ndarray, surface_min: int = SURFACE_MIN_PX) -> Bilan:
    """Compte les défauts trouvés et les fausses alertes d'une couche."""
    j = juger(vrai, predit, surface_min)
    return Bilan(len(j.reels.classes), int(j.trouves.sum()), int(j.bien_nommes.sum()),
                 int(j.jugeables.sum()), int(j.fausses.sum()), j.surface_fausse_alerte)
