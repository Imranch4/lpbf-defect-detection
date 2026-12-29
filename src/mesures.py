"""Mesures au niveau du pixel : précision, rappel, F1 et IoU. Les pixels non annotés sont ignorés."""
import numpy as np

from donnees import NON_ANNOTE
from regles import CLASSES_MODELE, DEFAUTS

NB_CLASSES = len(CLASSES_MODELE)


def confusion(vrai: np.ndarray, predit: np.ndarray) -> np.ndarray:
    """Tableau (7, 7) : ligne = vraie classe, colonne = classe prédite, valeur = nombre de pixels."""
    annotes = vrai != NON_ANNOTE
    paires = vrai[annotes].astype(np.int64) * NB_CLASSES + predit[annotes]
    return np.bincount(paires, minlength=NB_CLASSES**2).reshape(NB_CLASSES, NB_CLASSES)


def _scores(justes: float, signales: float, reels: float) -> dict[str, float]:
    """nan si la mesure n'a pas de sens, par exemple une classe absente de ces couches."""
    return {
        "precision": justes / signales if signales else float("nan"),
        "rappel": justes / reels if reels else float("nan"),
        "f1": 2 * justes / (signales + reels) if reels else float("nan"),
        "iou": justes / (signales + reels - justes) if reels else float("nan"),
    }


def scores_par_classe(tableau: np.ndarray) -> dict[int, dict[str, float]]:
    return {c: _scores(tableau[c, c], tableau[:, c].sum(), tableau[c].sum()) for c in CLASSES_MODELE}


def f1_moyen_defauts(tableau: np.ndarray) -> float:
    """Mesure principale : moyenne du F1 des 4 classes de défaut présentes."""
    return float(np.nanmean([scores_par_classe(tableau)[c]["f1"] for c in DEFAUTS]))


def scores_defaut_ou_non(tableau: np.ndarray) -> dict[str, float]:
    """Les 4 défauts réunis face à tout le reste (la suie n'est pas un défaut)."""
    d = list(DEFAUTS)
    return _scores(tableau[np.ix_(d, d)].sum(), tableau[:, d].sum(), tableau[d].sum())
