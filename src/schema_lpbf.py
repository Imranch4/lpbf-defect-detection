"""Dessine le schéma du procédé LPBF et des anomalies visibles.

Ce sont des dessins explicatifs, pas des images réelles.
Usage : python src/schema_lpbf.py
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # dessine dans un fichier, sans ouvrir de fenêtre
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Circle, Polygon, Rectangle

SORTIE = Path(__file__).resolve().parent.parent / "figures" / "01_schema_lpbf.png"
POUDRE, PIECE, RACLEUR, LASER, SOMBRE = "#d9d4c7", "#6b7a8f", "#2f3e52", "#d1495b", "#8f8877"


def cadre(ax, titre, sous_titre=""):
    ax.set(xlim=(0, 10), ylim=(0, 10), xticks=[], yticks=[], aspect="equal")
    ax.set_title(titre, fontsize=11, fontweight="bold", pad=6)
    ax.set_xlabel(sous_titre, fontsize=9)
    for bord in ax.spines.values():
        bord.set_color("#b5b5b5")


def vue_de_cote(ax, etape):
    """Machine vue de côté : pièce grise dans la poudre beige."""
    bas = 0.6 if etape == 4 else 1.2
    ax.add_patch(Rectangle((0.8, bas), 8.4, 0.5, color=RACLEUR))  # plateau
    ax.add_patch(Rectangle((0.8, bas + 0.5), 8.4, 3, color=POUDRE))
    ax.add_patch(Rectangle((3.2, bas + 0.5), 3.6, 3, color=PIECE))
    haut = bas + 3.5
    if etape == 1:
        ax.add_patch(Rectangle((0.8, haut), 4.2, 0.6, color=SOMBRE))
        ax.add_patch(Polygon([(5, haut), (5.6, haut + 0.6), (5.6, haut + 3), (5, haut + 3)], color=RACLEUR))
        ax.annotate("", (8.6, haut + 1.8), (6, haut + 1.8), arrowprops=dict(arrowstyle="->", lw=2, color=RACLEUR))
        return
    if etape < 4:
        ax.add_patch(Rectangle((0.8, haut), 8.4, 0.6, color=SOMBRE))
    if etape == 2:
        ax.add_patch(Rectangle((3.2, haut), 1.8, 0.6, color=PIECE))
        ax.plot([5, 5], [haut + 0.6, 9.6], color=LASER, lw=3)
        ax.add_patch(Circle((5, haut + 0.5), 0.35, color=LASER))
    if etape == 3:
        ax.add_patch(Rectangle((3.2, haut), 3.6, 0.6, color=PIECE))
        ax.add_patch(Rectangle((4.1, 8.3), 1.8, 1.1, color=RACLEUR))
        ax.add_patch(Polygon([(4.7, 8.3), (5.3, 8.3), (8.6, haut + 0.7), (1.4, haut + 0.7)], color="#f2c14e", alpha=0.35))
    if etape == 4:
        ax.add_patch(Rectangle((0.8, haut), 8.4, 0.6, color=POUDRE))
        ax.add_patch(Rectangle((3.2, haut), 3.6, 0.6, color=PIECE))
        ax.annotate("", (5, haut + 1.4), (5, haut + 4), arrowprops=dict(arrowstyle="->", lw=2, color=RACLEUR))


def vue_de_dessus(ax, anomalie, hasard):
    """Lit de poudre vu par la caméra. Le racleur va de gauche à droite."""
    ax.set_facecolor(POUDRE)
    if anomalie == "saut":
        for x in np.arange(3, 7.1, 0.8):
            ax.plot([x, x], [2.5, 7.5], color=SOMBRE, lw=2.5)
    elif anomalie == "trainee":
        ax.plot([0, 10], [6, 6], color=SOMBRE, lw=3)
    elif anomalie == "incomplet":
        ax.add_patch(Polygon([(6.4, 0), (7.2, 2.5), (6.1, 5), (7, 7.5), (6.5, 10), (10, 10), (10, 0)], color=SOMBRE))
    elif anomalie == "debris":
        for x, y, r in zip(hasard.uniform(1.5, 8.5, 14), hasard.uniform(1.5, 8.5, 14), hasard.uniform(0.12, 0.4, 14)):
            ax.add_patch(Circle((x, y), r, color=SOMBRE))
    elif anomalie == "surelevation":
        ax.add_patch(Rectangle((3, 3), 4, 4, fill=False, edgecolor=PIECE, lw=5))
    ax.annotate("", (3.2, 0.8), (0.6, 0.8), arrowprops=dict(arrowstyle="->", lw=1.8, color=LASER))


def main() -> None:
    hasard = np.random.default_rng(0)  # graine fixée : le dessin est toujours le même
    fig, axes = plt.subplots(2, 5, figsize=(14, 6.6), layout="constrained")
    etapes = ["1. Étaler", "2. Fondre", "3. Photographier", "4. Descendre"]
    details = ["le racleur pose la poudre", "le laser fond la pièce", "une caméra voit la couche", "puis on recommence"]
    for i, ax in enumerate(axes[0, :4]):
        cadre(ax, etapes[i], details[i])
        vue_de_cote(ax, i + 1)
    legende = axes[0, 4]
    legende.set(xlim=(0, 10), ylim=(0, 10), aspect="equal")
    legende.axis("off")
    couleurs = [(POUDRE, "poudre"), (SOMBRE, "nouvelle couche ou trace"), (PIECE, "métal fondu"), (RACLEUR, "machine")]
    for i, (couleur, nom) in enumerate(couleurs):
        legende.add_patch(Rectangle((0.3, 7.6 - i * 1.7), 1.1, 1, color=couleur))
        legende.text(1.9, 8.1 - i * 1.7, nom, va="center", fontsize=10)
    legende.annotate("", (1.5, 1.2), (0.2, 1.2), arrowprops=dict(arrowstyle="->", lw=1.8, color=LASER))
    legende.text(1.9, 1.2, "sens du racleur", va="center", fontsize=10)

    anomalies = [
        ("saut", "Saut du racleur", "lignes perpendiculaires"),
        ("trainee", "Traînée du racleur", "ligne parallèle"),
        ("incomplet", "Étalement incomplet", "zone sans assez de poudre"),
        ("debris", "Débris", "petites perturbations"),
        ("surelevation", "Surélévation", "la pièce dépasse"),
    ]
    for ax, (cle, titre, detail) in zip(axes[1], anomalies):
        cadre(ax, titre, detail)
        vue_de_dessus(ax, cle, hasard)
    fig.suptitle("Le procédé vu de côté (en haut) et cinq anomalies vues de dessus (en bas) : dessins, pas des images réelles", fontsize=11)
    fig.savefig(SORTIE, dpi=130)
    print(f"Schéma enregistré : {SORTIE.name}")


if __name__ == "__main__":
    main()
