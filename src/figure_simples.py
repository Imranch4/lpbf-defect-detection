"""Compare l'annotation et les méthodes simples sur des zones de couches de RÉGLAGE.

Usage : python src/figure_simples.py   (après « entrainer_simples.py regler »)
"""
import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Patch

from donnees import RACINE
from entrainer_simples import MODELES
from methodes_simples import ReglageOtsu, decider, indices, otsu, probabilites
from preparer import lire_prete
from regles import CLASSES_MODELE, DEFAUTS
from validation import tours

COULEURS = {2: "#257de0", 3: "#f2a600", 4: "#ec4647", 5: "#191919", 6: "#008a17"}
SOURCE = "Images : Peregrine v2021-03, Oak Ridge National Laboratory, doi.org/10.13139/ORNLNCCS/1779073"
ZONES = [  # couche, haut, gauche, titre
    (13, 700, 600, "Débris"),
    (21, 250, 1250, "Pièce qui dépasse"),
    (33, 950, 1000, "Suie et traînées"),
    (15, 700, 500, "Étalement incomplet"),
]
COTE, MARGE = 640, 128  # la marge évite les effets de bord dans les indices


def poser(gris: np.ndarray, masque: np.ndarray, couleurs: dict) -> np.ndarray:
    image = np.repeat(np.clip((gris + 3) / 6.2, 0, 1)[..., None], 3, axis=2)
    for classe, couleur in couleurs.items():
        ici = masque == classe
        image[ici] = 0.3 * image[ici] + 0.7 * np.array(matplotlib.colors.to_rgb(couleur))
    return image


def main() -> None:
    fig, axes = plt.subplots(len(ZONES), 4, figsize=(13.2, 13.9), layout="constrained")
    for ligne, (numero, y, x, titre) in zip(axes, ZONES):
        tour = next(t for t in tours() if numero in t.regler)
        modele = joblib.load(MODELES / f"simples_tour{tour.numero}.joblib")
        photos, masque = lire_prete(numero)
        seuille = otsu(photos, ReglageOtsu(*modele["otsu"]))  # sur l'image entière, comme en vrai
        large = np.s_[:, max(0, y - MARGE) : y + COTE + MARGE, max(0, x - MARGE) : x + COTE + MARGE]
        dy, dx = y - max(0, y - MARGE), x - max(0, x - MARGE)
        probas = probabilites(modele["foret"], indices(photos[large]))
        foret = decider(probas, modele["frequences"], modele["prudence"])[dy : dy + COTE, dx : dx + COTE]
        zone = np.s_[y : y + COTE, x : x + COTE]
        fond = photos[1][zone]
        vues = [poser(fond, foret, {}), poser(fond, masque[zone], COULEURS), poser(fond, seuille[zone], {1: "#6a4ce2"}), poser(fond, foret, COULEURS)]
        for ax, vue in zip(ligne, vues):
            ax.imshow(vue, interpolation="nearest")
            ax.set(xticks=[], yticks=[])
        ligne[0].set_ylabel(f"{titre}\n(couche {numero})", fontsize=11)
    for ax, titre in zip(axes[0], ("Photo après étalement", "Annotation des experts", "Otsu", "Random Forest")):
        ax.set_title(titre, fontsize=12)
    entrees = [Patch(color=COULEURS[c], label=CLASSES_MODELE[c]) for c in (*DEFAUTS, 6)]
    entrees.append(Patch(color="#6a4ce2", label="Défaut selon Otsu"))
    fig.legend(handles=entrees, loc="outside lower center", ncols=6, frameon=False, fontsize=10, title=SOURCE, title_fontsize=8)
    fig.savefig(RACINE / "figures" / "06_methodes_simples.png", dpi=90)


if __name__ == "__main__":
    main()
