"""Applique les règles du cahier des charges aux annotations : combien de défauts à trouver ?

Usage : python src/compter_defauts.py
"""
import json
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from donnees import GROUPES, NON_ANNOTE, RACINE, lire_couche, lister_couches
from regles import CLASSES_MODELE, DEFAUTS, SURFACE_MIN_PX, regrouper, trouver_defauts

RESULTATS = RACINE / "docs" / "resultats" / "03_defauts.json"
SURFACES_ESSAYEES = (50, SURFACE_MIN_PX, 200)


def compter(numero: int) -> tuple[int, dict, np.ndarray]:
    masque = regrouper(lire_couche(numero).masque)
    comptes = {}
    for surface_min in SURFACES_ESSAYEES:
        classes = trouver_defauts(masque, surface_min).classes
        comptes[surface_min] = {c: int((classes == c).sum()) for c in DEFAUTS}
    pixels = np.bincount(masque[masque != NON_ANNOTE], minlength=len(CLASSES_MODELE))
    return numero, comptes, pixels


def main() -> None:
    with ThreadPoolExecutor(3) as fils:
        lignes = {n: (c, p) for n, c, p in fils.map(compter, lister_couches())}
    total = sum(p for _, p in lignes.values())
    par_groupe = np.array([sum(lignes[n][1] for n in g) for g in GROUPES])
    resultat = {
        "classes_du_modele": {
            nom: {"part_%": round(100 * total[c] / total.sum(), 3), "groupes": int((par_groupe[:, c] > 0).sum()),
                  "part_du_groupe_principal_%": round(100 * par_groupe[:, c].max() / total[c], 1)}
            for c, nom in CLASSES_MODELE.items()
        },
        "defauts_selon_surface_min": {
            s: {**{CLASSES_MODELE[c]: sum(v[s][c] for v, _ in lignes.values()) for c in DEFAUTS},
                "total": sum(sum(v[s].values()) for v, _ in lignes.values()),
                "mediane_par_couche": float(np.median([sum(v[s].values()) for v, _ in lignes.values()])),
                "couches_sans_defaut": [n for n, (v, _) in lignes.items() if not sum(v[s].values())]}
            for s in SURFACES_ESSAYEES
        },
        "defauts_par_couche": {n: {CLASSES_MODELE[c]: k for c, k in v[SURFACE_MIN_PX].items() if k} for n, (v, _) in lignes.items()},
    }
    RESULTATS.write_text(json.dumps(resultat, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(resultat, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
