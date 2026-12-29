"""Répartition des couches pour la validation croisée en 5 parties.

Usage : python src/validation.py   (affiche les tours et dessine la figure)
"""
from typing import NamedTuple

import numpy as np

from donnees import GROUPES, RACINE
from regles import CLASSES_MODELE, DEFAUTS

# Meilleure répartition trouvée par src/repartir.py, qui les essaie toutes. Ne plus la changer.
PARTIES = ((4, 15, 16, 18), (6, 20, 21, 22), (7, 8, 17, 33), (10, 11, 12, 13), (14, 19, 161, 216))


class Tour(NamedTuple):
    numero: int
    apprendre: tuple[int, ...]  # 3 parties : le modèle apprend dessus
    regler: tuple[int, ...]  # 1 partie : choisir quand s'arrêter, fixer les seuils
    tester: tuple[int, ...]  # 1 partie : jamais vue avant la mesure finale


def tours() -> list[Tour]:
    """Les 5 tours : chaque partie sert une fois à tester et une fois à régler."""
    nombre = len(PARTIES)
    resultat = []
    for i in range(nombre):
        regler = (i + 1) % nombre
        apprendre = tuple(sorted(n for j, p in enumerate(PARTIES) if j not in (i, regler) for n in p))
        resultat.append(Tour(i + 1, apprendre, PARTIES[regler], PARTIES[i]))
    return resultat


def dessiner() -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle

    styles = {"apprendre": ("#cce3fd", "#191919"), "régler": ("#84b9f3", "#191919"), "tester": ("#0e3d7e", "#ffffff")}
    fig, ax = plt.subplots(figsize=(11, 4.6), layout="constrained")
    for ligne, tour in enumerate(tours()):
        for colonne, partie in enumerate(PARTIES):
            role = "tester" if partie == tour.tester else "régler" if partie == tour.regler else "apprendre"
            fond, encre = styles[role]
            ax.add_patch(Rectangle((colonne + 0.02, ligne + 0.04), 0.96, 0.92, color=fond))
            ax.text(colonne + 0.5, ligne + 0.5, role, ha="center", va="center", fontsize=11, color=encre,
                    fontweight="bold" if role == "tester" else "normal")
    ax.set(xlim=(0, 5), ylim=(5, 0))
    ax.xaxis.tick_top()
    ax.set_xticks(np.arange(5) + 0.5, [f"Partie {i + 1}\ncouches {', '.join(map(str, p))}" for i, p in enumerate(PARTIES)], fontsize=10)
    ax.set_yticks(np.arange(5) + 0.5, [f"Tour {i + 1}" for i in range(5)], fontsize=11)
    ax.tick_params(length=0)
    for bord in ax.spines.values():
        bord.set_visible(False)
    fig.savefig(RACINE / "figures" / "05_validation.png", dpi=120)


def main() -> None:
    from repartir import defauts_par_groupe

    par_groupe = defauts_par_groupe()
    print("partie | couches | " + " | ".join(CLASSES_MODELE[c] for c in DEFAUTS))
    for i, partie in enumerate(PARTIES):
        dedans = [g[0] in partie for g in GROUPES]
        print(i + 1, "|", partie, "|", " | ".join(map(str, par_groupe[dedans].sum(axis=0))), "| groupes", sum(dedans))
    print("\nGroupes où chaque défaut est présent, parmi les couches d'apprentissage :")
    for tour in tours():
        dedans = [g[0] in tour.apprendre for g in GROUPES]
        print(f"tour {tour.numero} | apprendre {tour.apprendre} |", " | ".join(map(str, (par_groupe[dedans] > 0).sum(axis=0))))
    dessiner()


if __name__ == "__main__":
    main()
