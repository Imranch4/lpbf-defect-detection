"""Cherche la répartition la plus équilibrée des 14 groupes de couches en 5 parties.

Usage : python src/repartir.py
Toutes les répartitions possibles sont essayées. Le résultat est recopié une fois pour
toutes dans src/validation.py.
"""
import json
from collections.abc import Iterator
from itertools import combinations

import numpy as np

from donnees import GROUPES, RACINE
from regles import CLASSES_MODELE, DEFAUTS

NB_PARTIES, COUCHES_PAR_PARTIE = 5, 4


def defauts_par_groupe() -> np.ndarray:
    """Tableau (14 groupes, 4 classes) : nombre de défauts, d'après le cahier des charges."""
    fichier = RACINE / "docs" / "resultats" / "03_defauts.json"
    par_couche = json.loads(fichier.read_text(encoding="utf-8"))["defauts_par_couche"]
    return np.array([[sum(par_couche[str(n)].get(CLASSES_MODELE[c], 0) for n in g) for c in DEFAUTS] for g in GROUPES])


def repartitions(restants: tuple[int, ...], tailles: list[int]) -> Iterator[tuple[tuple[int, ...], ...]]:
    """Toutes les façons de ranger les groupes en parties de 4 couches exactement."""
    if not restants:
        yield ()
        return
    premier, autres = restants[0], restants[1:]
    for nombre in range(COUCHES_PAR_PARTIE):
        for ajout in combinations(autres, nombre):
            partie = (premier, *ajout)
            if sum(tailles[g] for g in partie) == COUCHES_PAR_PARTIE:
                reste = tuple(g for g in autres if g not in ajout)
                for suite in repartitions(reste, tailles):
                    yield (partie, *suite)


def desequilibre(parties: np.ndarray) -> float:
    """Écart à une répartition idéale : 0 = chaque partie a un cinquième de chaque type de défaut.

    La racine carrée évite qu'une seule couche très chargée décide de tout.
    """
    racines = np.sqrt(parties)
    return float(((racines / racines.sum(axis=0) - 1 / NB_PARTIES) ** 2).sum())


def main() -> None:
    defauts = defauts_par_groupe()
    possibles, valables = 0, []
    for choix in repartitions(tuple(range(len(GROUPES))), [len(g) for g in GROUPES]):
        possibles += 1
        comptes = np.array([defauts[list(partie)].sum(axis=0) for partie in choix])
        if (comptes > 0).all():  # chaque partie contient les 4 types de défaut
            valables.append((desequilibre(comptes), choix))
    score, choix = min(valables)
    parties = tuple(sorted(tuple(sorted(n for g in partie for n in GROUPES[g])) for partie in choix))
    print(f"{possibles} répartitions possibles, {len(valables)} avec les 4 types de défaut dans chaque partie")
    print(f"Déséquilibre : {score:.4f} pour la meilleure, {np.median([s for s, _ in valables]):.4f} en médiane")
    print("PARTIES =", parties)


if __name__ == "__main__":
    main()
