"""Indicateurs par couche : surface anormale, nombre et taille des défauts, score de risque.

Usage : python src/indicateurs.py   (après « evaluer.py mesurer »)

Le score de risque est un indicateur construit, PAS une probabilité de défaut.
Ses poids sont des choix de ce projet, expliqués dans docs/09_indicateurs.md.
"""
import json
from concurrent.futures import ThreadPoolExecutor
from typing import NamedTuple

import cv2
import numpy as np
from sklearn.metrics import mean_absolute_error

from donnees import GROUPES, NON_ANNOTE, RACINE, lister_couches
from evaluer import intervalle, lire_prediction, tirages_de_groupes
from preparer import lire_prete
from regles import CLASSES_MODELE, DEFAUTS, ECART_MAX_PX, SURFACE_MIN_PX, _agrandir, trouver_defauts

RESULTATS = RACINE / "docs" / "resultats" / "09_indicateurs.json"
PIECE, DEPASSE, SUIE = 1, 4, 6
MM2_PAR_PIXEL = 0.01  # 1 pixel = environ 0,1 mm de côté


class Poids(NamedTuple):
    gravite: dict[int, int] = {4: 3, 3: 2, 5: 2, 2: 1}  # par classe de défaut, de 1 à 3
    tailles_mm2: tuple[float, ...] = (10, 100)  # moins de 10 mm² : 1 ; moins de 100 : 2 ; au-delà : 3
    pres_d_une_piece: int = 2  # multiplicateur si le défaut touche une pièce, à 2 mm près


POIDS = Poids()
DEMI_SCORE = 100  # nombre de points qui donne un score de 50 sur 100
# Autres poids défendables : si l'ordre des couches changeait beaucoup, le score serait trop arbitraire.
VARIANTES = {
    "même gravité pour tous les défauts": Poids(gravite={2: 1, 3: 1, 4: 1, 5: 1}),
    "traînée plus grave (2)": Poids(gravite={4: 3, 3: 2, 5: 2, 2: 2}),
    "étalement incomplet plus grave (3)": Poids(gravite={4: 3, 3: 3, 5: 2, 2: 1}),
    "sans tenir compte de la taille": Poids(tailles_mm2=()),
    "sans tenir compte de la position": Poids(pres_d_une_piece=1),
}


class Zone(NamedTuple):
    """Un défaut à faire vérifier."""
    classe: int
    surface_mm2: float
    pres_d_une_piece: bool
    cadre: tuple[int, int, int, int]  # haut, bas, gauche, droite, en pixels
    numero: int = 0  # numéro du défaut dans trouver_defauts, à partir de 1


def points(zone: Zone, poids: Poids = POIDS) -> int:
    """Gravité x taille x position : de 1 à 18."""
    taille = 1 + sum(zone.surface_mm2 >= s for s in poids.tailles_mm2)
    return poids.gravite[zone.classe] * taille * (poids.pres_d_une_piece if zone.pres_d_une_piece else 1)


def score_risque(zones: list[Zone], poids: Poids = POIDS) -> float:
    """De 0 à 100. Il monte vite avec les premiers défauts, puis de moins en moins : il ne dépasse jamais 100."""
    total = sum(points(z, poids) for z in zones)
    return 100 * total / (total + DEMI_SCORE)


def pres_des_pieces(masque: np.ndarray) -> np.ndarray:
    """Pixels à 2 mm ou moins d'une pièce. Les fragments de moins de 1 mm² sont ignorés."""
    pieces = np.isin(masque, (PIECE, DEPASSE)).astype(np.uint8)
    _, etiquettes, stats, _ = cv2.connectedComponentsWithStats(pieces, connectivity=8)
    vraies = stats[:, cv2.CC_STAT_AREA] >= SURFACE_MIN_PX
    vraies[0] = False
    return _agrandir(vraies[etiquettes], ECART_MAX_PX).astype(bool)


def lister_zones(masque: np.ndarray) -> list[Zone]:
    """Tous les défauts d'un masque, du plus prioritaire au moins prioritaire."""
    defauts = trouver_defauts(masque)
    proche = pres_des_pieces(masque)
    y, x = np.nonzero(defauts.etiquettes)
    numeros = defauts.etiquettes[y, x] - 1
    n = len(defauts.classes)
    haut, gauche = np.full(n, masque.shape[0]), np.full(n, masque.shape[1])
    bas, droite = np.zeros(n, int), np.zeros(n, int)
    np.minimum.at(haut, numeros, y), np.maximum.at(bas, numeros, y + 1)
    np.minimum.at(gauche, numeros, x), np.maximum.at(droite, numeros, x + 1)
    touche = np.bincount(numeros[proche[y, x]], minlength=n) > 0
    zones = [Zone(int(c), round(float(s * MM2_PAR_PIXEL), 2), bool(t or c == DEPASSE), (int(h), int(b), int(g), int(d)), i)
             for i, (c, s, t, h, b, g, d) in enumerate(zip(defauts.classes, defauts.surfaces, touche, haut, bas, gauche, droite), 1)]
    return sorted(zones, key=lambda z: (-points(z), -z.surface_mm2))


def indicateurs(masque: np.ndarray, zones: list[Zone] | None = None) -> dict:
    """Résumé d'une couche. Les pixels non annotés (-1) ne comptent pas."""
    zones = lister_zones(masque) if zones is None else zones
    mesures = max(1, int((masque != NON_ANNOTE).sum()))
    surfaces = [z.surface_mm2 for z in zones]
    return {
        "score_risque": round(score_risque(zones), 1),
        "surface_anormale_%": round(100 * int(np.isin(masque, DEFAUTS).sum()) / mesures, 3),
        "nombre_defauts": len(zones),
        "defauts_par_classe": {CLASSES_MODELE[c]: sum(z.classe == c for z in zones) for c in DEFAUTS},
        "defauts_pres_d_une_piece": sum(z.pres_d_une_piece for z in zones),
        "taille_mediane_mm2": round(float(np.median(surfaces)), 1) if surfaces else 0.0,
        "plus_grand_mm2": round(max(surfaces, default=0.0), 1),
        "suie_%": round(100 * int((masque == SUIE).sum()) / mesures, 3),  # mesurée, hors du score
    }


SOURCES = {"annotation": "Annotation", "unet": "U-Net", "foret": "Random Forest"}
COMPARES = ("score_risque", "surface_anormale_%", "nombre_defauts", "plus_grand_mm2")
A_VERIFIER = 5  # « les 5 couches à vérifier d'abord »


def analyser_couche(numero: int) -> dict:
    _, vrai = lire_prete(numero)
    ligne = {}
    for source in SOURCES:
        masque = vrai if source == "annotation" else np.where(vrai == NON_ANNOTE, NON_ANNOTE, lire_prediction(source, numero).astype(np.int8))
        zones = lister_zones(masque)
        ligne[source] = indicateurs(masque, zones) | {"variantes": {nom: score_risque(zones, p) for nom, p in VARIANTES.items()}}
    print("couche", numero, "faite", flush=True)
    return ligne


def rangs(valeurs: np.ndarray) -> np.ndarray:
    """Rang moyen de chaque valeur, ligne par ligne ; les ex æquo partagent leur rang."""
    a = valeurs[..., :, None]
    b = valeurs[..., None, :]
    return (b < a).sum(-1) + ((b == a).sum(-1) + 1) / 2


def accord_des_rangs(a: np.ndarray, b: np.ndarray) -> float:
    """Corrélation de Spearman : 1 = même ordre, 0 = aucun lien, -1 = ordre inverse."""
    return float(np.corrcoef(rangs(a), rangs(b))[0, 1])


def premieres(valeurs: np.ndarray, couches: list[int]) -> list[int]:
    return [couches[i] for i in np.argsort(-valeurs, kind="stable")[:A_VERIFIER]]


def comparer_a_l_annotation(par_couche: dict[int, dict]) -> dict:
    couches = list(par_couche)
    position = {n: i for i, n in enumerate(couches)}
    tirages = [np.concatenate([[position[n] for n in g] * k for g, k in zip(GROUPES, tirage) if k]) for tirage in tirages_de_groupes(2000)]
    resultat = {}
    for source in ("unet", "foret"):
        resultat[SOURCES[source]] = {}
        for nom in COMPARES:
            vrai, predit = (np.array([par_couche[n][s][nom] for n in couches], float) for s in ("annotation", source))
            tires = np.array([accord_des_rangs(vrai[t].astype(float), predit[t].astype(float)) for t in map(lambda t: t.astype(int), tirages)])
            attendues, proposees = premieres(vrai, couches), premieres(predit, couches)
            resultat[SOURCES[source]][nom] = {
                "accord_des_rangs": round(accord_des_rangs(vrai, predit), 3), "accord_95%": intervalle(tires),
                "ecart_moyen": round(float(mean_absolute_error(vrai, predit)), 3),
                "ecart_moyen_signe": round(float((predit - vrai).mean()), 3),
                "5_premieres_annotation": attendues, "5_premieres_modele": proposees, "en_commun": len(set(attendues) & set(proposees)),
            }
    return resultat


def main() -> None:
    couches = lister_couches()
    with ThreadPoolExecutor(3) as fils:
        par_couche = dict(zip(couches, fils.map(analyser_couche, couches)))
    base = np.array([par_couche[n]["annotation"]["score_risque"] for n in couches])
    effet = {}
    for nom in VARIANTES:
        autre = np.array([par_couche[n]["annotation"]["variantes"][nom] for n in couches])
        effet[nom] = {"accord_des_rangs": round(accord_des_rangs(base, autre), 3), "5_premieres_en_commun": len(set(premieres(base, couches)) & set(premieres(autre, couches)))}
    resultat = {
        "poids": {"gravite": {CLASSES_MODELE[c]: g for c, g in POIDS.gravite.items()}, "tailles_mm2": POIDS.tailles_mm2,
                  "pres_d_une_piece": POIDS.pres_d_une_piece, "points_pour_un_score_de_50": DEMI_SCORE},
        "comparaison_a_l_annotation": comparer_a_l_annotation(par_couche),
        "effet_des_poids_sur_l_ordre_des_couches": effet,
        "par_couche": {n: {SOURCES[s]: {k: v for k, v in par_couche[n][s].items() if k != "variantes"} for s in SOURCES} for n in couches},
    }
    RESULTATS.write_text(json.dumps(resultat, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps({k: v for k, v in resultat.items() if k != "par_couche"}, ensure_ascii=False, indent=1))
    for n in couches:
        print(n, *(f"{SOURCES[s]} {par_couche[n][s]['score_risque']} ({par_couche[n][s]['nombre_defauts']} déf., {par_couche[n][s]['surface_anormale_%']} %)" for s in SOURCES), sep=" | ")


if __name__ == "__main__":
    main()
