"""Score de risque de chaque couche : annotation contre U-Net.

Usage : python src/figure_indicateurs.py   (après « indicateurs.py »)
"""
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from donnees import RACINE
from indicateurs import RESULTATS

BLEU, NOIR, GRIS, ENCRE = "#2a78d6", "#191919", "#c3c2b7", "#52514e"


def main() -> None:
    couches = json.loads(RESULTATS.read_text(encoding="utf-8"))["par_couche"]
    ordre = sorted(couches, key=lambda n: -couches[n]["Annotation"]["score_risque"])
    fig, ax = plt.subplots(figsize=(10, 7.6), layout="constrained")
    for y, n in enumerate(ordre):
        vrai, predit = couches[n]["Annotation"]["score_risque"], couches[n]["U-Net"]["score_risque"]
        ax.plot([vrai, predit], [y, y], color=GRIS, linewidth=2.5, zorder=2, solid_capstyle="round")
        ax.scatter(vrai, y, s=85, color=NOIR, edgecolor="white", linewidth=1.5, zorder=4)
        ax.scatter(predit, y, s=85, color=BLEU, edgecolor="white", linewidth=1.5, zorder=3)
        ecart = predit - vrai
        ax.text(101, y, f"{ecart:+.0f}".replace("-", "−"), va="center", ha="right", fontsize=9.5, color=ENCRE,
                fontweight="bold" if abs(ecart) >= 30 else "normal")
    ax.text(101, -1, "écart", ha="right", va="center", fontsize=9.5, color=ENCRE)
    ax.set_yticks(range(len(ordre)), [f"Couche {n}" for n in ordre])
    ax.set(xlim=(0, 102), ylim=(len(ordre) - 0.4, -1.5), xticks=range(0, 101, 20), xlabel="Score de risque (indicateur construit, pas une probabilité)")
    ax.set_title("Le U-Net surestime souvent le score, mais rate la couche 22", fontsize=12.5, loc="left")
    ax.grid(axis="x", color="#e6e5e0", linewidth=0.8, zorder=0)
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0, colors=ENCRE)
    traits = [plt.Line2D([], [], color=c, marker="o", markersize=9, linestyle="") for c in (NOIR, BLEU)]
    fig.legend(traits, ["Selon l'annotation des experts", "Selon le U-Net"], loc="outside lower center", ncols=2, frameon=False)
    fig.savefig(RACINE / "figures" / "09_score_risque.png", dpi=110)


if __name__ == "__main__":
    main()
