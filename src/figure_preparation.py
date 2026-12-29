"""Montre l'effet de la normalisation et le découpage en carrés.

Usage : python src/figure_preparation.py   (après src/preparer.py)
"""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Rectangle

from donnees import RACINE, lister_couches
from preparer import COTE, DOSSIER_PRET, Recolleur, coins, extraire, gris_poudre, normaliser, table_normalisation

BLEU, ENCRE, GRIS = "#257de0", "#191919", "#666666"


def main() -> None:
    avant, apres = [], []
    for numero in lister_couches():
        with np.load(DOSSIER_PRET / f"{numero:04d}.npz", allow_pickle=False) as f:
            photos = f["photos"]
        comptes = np.bincount(photos[1].ravel(), minlength=256)
        avant.append(100 * comptes / comptes.sum())
        apres.append((table_normalisation(gris_poudre(photos[1])), avant[-1]))
        if numero == 13:
            exemple = normaliser(photos)

    # Contrôle sur une vraie couche : découper puis recoller doit redonner l'image.
    recolleur = Recolleur(2, *exemple.shape[1:])
    for coin in coins(*exemple.shape[1:]):
        recolleur.ajouter(extraire(exemple, coin), coin)
    print(f"Écart maximal après découpage et recollage : {np.abs(recolleur.resultat() - exemple).max():.1e}")

    fig, (a, b, c) = plt.subplots(1, 3, figsize=(14, 4.9), layout="constrained", width_ratios=(1, 1, 1.05))
    for courbe in avant:
        a.plot(courbe, color=BLEU, lw=1.3, alpha=0.55)
    a.set(xlim=(60, 130), ylim=(0, None), xlabel="Niveau de gris", ylabel="% des pixels de la photo")
    a.set_title("Avant : la poudre change de gris", loc="left", fontsize=12)
    for valeurs, courbe in apres:
        b.plot(valeurs, courbe, color=BLEU, lw=1.3, alpha=0.55)
    b.axvline(0, color=ENCRE, lw=1, ls=(0, (4, 3)))
    b.set(xlim=(-2, 2), ylim=(0, None), xlabel="Valeur normalisée (0 = poudre)")
    b.set_title("Après : la poudre est à 0 partout", loc="left", fontsize=12)
    for ax in (a, b):
        ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(colors=GRIS)
        ax.grid(axis="y", color="#eeeeee")
        ax.set_axisbelow(True)

    c.imshow(exemple[0], cmap="gray", vmin=-3, vmax=3.2)
    hauteur = exemple.shape[1]
    for y, x in coins(hauteur, hauteur):
        c.plot(x + COTE / 2, y + COTE / 2, ".", color="#f2a600", ms=6)
    y, x = coins(hauteur, hauteur)[30]
    c.add_patch(Rectangle((x, y), COTE, COTE, fill=False, edgecolor="#f2a600", lw=2.5))
    c.set(xticks=[], yticks=[])
    c.set_title("Un carré de 512 pixels (couche 13)", loc="left", fontsize=12)
    c.set_xlabel("Peregrine v2021-03, ORNL, doi.org/10.13139/ORNLNCCS/1779073", fontsize=7.5, color=GRIS)
    fig.supxlabel("Photos après étalement, une courbe par couche (à gauche et au centre)", fontsize=9, color=GRIS)
    fig.savefig(RACINE / "figures" / "04_preparation.png", dpi=110)


if __name__ == "__main__":
    main()
