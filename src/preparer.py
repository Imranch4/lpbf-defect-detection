"""Prépare les images : normalisation, découpage en carrés, puis recollage.

Usage : python src/preparer.py   (écrit data/processed/couches/)

Aucun réglage n'est calculé sur l'ensemble des couches : chaque photo est normalisée
seule, donc une couche de test n'influence jamais les autres.
"""
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np

from donnees import RACINE, lire_couche, lister_couches
from regles import CLASSES_MODELE, DEFAUTS, regrouper

DOSSIER_PRET = RACINE / "data" / "processed" / "couches"
RESULTATS = RACINE / "docs" / "resultats" / "04_preparation.json"

COTE = 512  # côté d'un carré : environ 5 cm, pour voir le contexte autour d'un défaut
PAS = 256  # écart maximal entre deux carrés : ils se recouvrent au moins de moitié
ETIREMENT = 10  # plus il est grand, plus les petits écarts autour de la poudre ressortent
ECART_PHOTOS_MAX = 0.20  # écart accepté entre les gris de poudre des deux photos d'une couche


def gris_poudre(photo: np.ndarray) -> int:
    """Gris le plus fréquent de la photo : c'est celui de la poudre, qui domine toujours.

    La médiane serait faussée par les grandes pièces, très claires après la fusion.
    Cela marche parce que le métal est granuleux : ses gris sont étalés, sans pic.
    """
    comptes = np.bincount(photo.ravel(), minlength=256).astype(np.float64)
    lisse = cv2.GaussianBlur(comptes[None], (0, 0), 2)[0]
    return int(lisse[1:255].argmax()) + 1  # 0 et 255 exclus : pixels saturés


def verifier_poudre(photos: np.ndarray, numero: int) -> list[int]:
    """Refuse une couche si ses deux photos ne donnent pas à peu près le même gris de poudre.

    Après l'étalement, la poudre couvre presque tout : cette photo sert de témoin.
    """
    fusion, etalement = (gris_poudre(p) for p in photos)
    if abs(fusion / etalement - 1) > ECART_PHOTOS_MAX:
        raise ValueError(f"Couche {numero} : gris de la poudre incohérent ({fusion} puis {etalement})")
    return [fusion, etalement]


def table_normalisation(poudre: int) -> np.ndarray:
    """Valeur normalisée de chacun des 256 niveaux de gris : 0 pour la poudre."""
    ecart = np.arange(256) / poudre - 1  # -0,1 = 10 % plus sombre que la poudre
    return np.arcsinh(ETIREMENT * ecart).astype(np.float32)


def normaliser(photos: np.ndarray) -> np.ndarray:
    """Met la poudre à 0 dans chaque photo, étire les petits écarts et comprime les grands."""
    return np.stack([table_normalisation(gris_poudre(photo))[photo] for photo in photos])


def positions(longueur: int, cote: int = COTE, pas: int = PAS) -> list[int]:
    """Débuts des carrés, espacés régulièrement, du premier au dernier pixel."""
    if longueur < cote:
        raise ValueError(f"Image trop petite : {longueur} pixels pour des carrés de {cote}")
    nombre = int(np.ceil((longueur - cote) / pas)) + 1
    return np.linspace(0, longueur - cote, nombre).round().astype(int).tolist()


def coins(hauteur: int, largeur: int, cote: int = COTE, pas: int = PAS) -> list[tuple[int, int]]:
    return [(y, x) for y in positions(hauteur, cote, pas) for x in positions(largeur, cote, pas)]


def extraire(tableau: np.ndarray, coin: tuple[int, int], cote: int = COTE) -> np.ndarray:
    """Un carré, pour une image (H, L) comme pour une pile d'images (n, H, L)."""
    y, x = coin
    return tableau[..., y : y + cote, x : x + cote]


class Recolleur:
    """Recolle les prédictions des carrés. Le centre d'un carré compte plus que son bord,

    car au bord le modèle voit moins de contexte.
    """

    def __init__(self, canaux: int, hauteur: int, largeur: int, cote: int = COTE):
        rampe = np.minimum(np.arange(cote) + 1, cote - np.arange(cote)).astype(np.float32)
        self.fenetre = np.outer(rampe, rampe) / rampe.max() ** 2
        self.somme = np.zeros((canaux, hauteur, largeur), np.float32)
        self.poids = np.zeros((hauteur, largeur), np.float32)
        self.cote = cote

    def ajouter(self, carre: np.ndarray, coin: tuple[int, int]) -> None:
        extraire(self.somme, coin, self.cote)[...] += carre * self.fenetre
        extraire(self.poids, coin, self.cote)[...] += self.fenetre

    def resultat(self) -> np.ndarray:
        if (self.poids == 0).any():
            raise ValueError("Une partie de l'image n'est couverte par aucun carré")
        return self.somme / self.poids


def lire_prete(numero: int, dossier: Path = DOSSIER_PRET) -> tuple[np.ndarray, np.ndarray]:
    """Photos normalisées (2, H, L) et masque aux classes du modèle (H, L)."""
    with np.load(dossier / f"{numero:04d}.npz", allow_pickle=False) as f:
        return normaliser(f["photos"]), f["masque"]


def preparer(numero: int) -> dict:
    couche = lire_couche(numero)
    poudre = verifier_poudre(couche.images, numero)
    masque = regrouper(couche.masque)
    # On garde les photos d'origine en 8 bits : fichier léger, normalisation refaite à la lecture.
    np.savez_compressed(DOSSIER_PRET / f"{numero:04d}.npz", photos=couche.images, masque=masque)
    carres = [extraire(masque, c) for c in coins(*masque.shape)]
    return {
        "gris_poudre": poudre,
        "mediane": [float(np.median(p)) for p in couche.images],
        "carres": len(carres),
        "carres_avec_defaut": {CLASSES_MODELE[c]: sum(bool((k == c).any()) for k in carres) for c in DEFAUTS},
    }


def main() -> None:
    DOSSIER_PRET.mkdir(parents=True, exist_ok=True)
    numeros = lister_couches()
    with ThreadPoolExecutor(3) as fils:
        couches = dict(zip(numeros, fils.map(preparer, numeros)))
    gris = np.array([c["gris_poudre"] for c in couches.values()])
    resultat = {
        "cote_px": COTE,
        "pas_max_px": PAS,
        "carres_total": sum(c["carres"] for c in couches.values()),
        "carres_avec_defaut": {CLASSES_MODELE[d]: sum(c["carres_avec_defaut"][CLASSES_MODELE[d]] for c in couches.values()) for d in DEFAUTS},
        "gris_poudre_min_max": {"apres_fusion": [int(gris[:, 0].min()), int(gris[:, 0].max())],
                                "apres_etalement": [int(gris[:, 1].min()), int(gris[:, 1].max())]},
        "taille_dossier_Mo": round(sum(f.stat().st_size for f in DOSSIER_PRET.glob("*.npz")) / 1e6),
        "couches": couches,
    }
    RESULTATS.write_text(json.dumps(resultat, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps({k: v for k, v in resultat.items() if k != "couches"}, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
