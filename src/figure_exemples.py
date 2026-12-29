"""Trois exemples sur des couches de TEST : une réussite, une fausse alerte et des défauts manqués.

Usage : python src/figure_exemples.py   (après l'évaluation finale)
"""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Patch

from affichage import COULEURS
from donnees import RACINE
from evaluer import lire_prediction
from figure_simples import SOURCE, poser
from preparer import lire_prete
from regles import CLASSES_MODELE, DEFAUTS

EXEMPLES = [  # couche, haut, gauche, côté, titre
    (15, 700, 500, 640, "Réussite\nétalement incomplet (couche 15)"),
    (17, 0, 1450, 875, "Fausse alerte\nbord trop éclairé (couche 17)"),
    (33, 480, 560, 500, "Défauts manqués\ntraînées fines (couche 33)"),
]


def main() -> None:
    fig, axes = plt.subplots(3, 3, figsize=(8.4, 9.1), layout="constrained")
    for ligne, (numero, y, x, cote, titre) in zip(axes, EXEMPLES):
        photos, vrai = lire_prete(numero)
        zone = np.s_[y : y + cote, x : x + cote]
        fond, vrai, predit = photos[1][zone], vrai[zone], lire_prediction("unet", numero)[zone]
        for ax, vue in zip(ligne, (poser(fond, vrai, {}), poser(fond, vrai, COULEURS), poser(fond, predit, COULEURS))):
            ax.imshow(vue, interpolation="antialiased")
            ax.set(xticks=[], yticks=[])
        ligne[0].set_ylabel(titre, fontsize=10.5)
    for ax, titre in zip(axes[0], ("Photo après étalement", "Annotation des experts", "U-Net")):
        ax.set_title(titre, fontsize=11.5)
    entrees = [Patch(color=COULEURS[c], label=CLASSES_MODELE[c]) for c in (*DEFAUTS, 6)]
    fig.legend(handles=entrees, loc="outside lower center", ncols=3, frameon=False, fontsize=10, title=SOURCE, title_fontsize=7)
    fig.savefig(RACINE / "figures" / "11_exemples.png", dpi=120)


if __name__ == "__main__":
    main()
