"""Figure de l'évaluation finale : scores par classe et fausses alertes par couche.

Usage : python src/figure_evaluation.py   (après « evaluer.py resumer »)
"""
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from donnees import RACINE
from evaluer import FAUSSES_MAX, METHODES, PAR_COUCHE, RESUME
from regles import CLASSES_MODELE, DEFAUTS, SURFACE_MIN_PX

COULEURS_METHODES = {"Otsu": "#c3c2b7", "Random Forest": "#7d7c77", "U-Net": "#2a78d6"}
ENCRE = "#52514e"


def virgule(valeur: float, decimales: int = 2) -> str:
    return f"{valeur:.{decimales}f}".replace(".", ",")


def scores(ax, methodes: dict) -> None:
    lignes = [("Moyenne des 4 défauts", {m: methodes[m]["f1_moyen_defauts"] for m in ("Random Forest", "U-Net")})]
    lignes += [(CLASSES_MODELE[c], {m: methodes[m]["par_classe"][CLASSES_MODELE[c]]["f1"] for m in ("Random Forest", "U-Net")}) for c in DEFAUTS]
    lignes += [("Défaut ou non", {m: methodes[m]["defaut_ou_non"]["f1"] for m in METHODES.values()})]
    y, reperes = 0.0, []
    for nom, valeurs in lignes:
        reperes.append((y + 0.36 * (len(valeurs) - 1) / 2, nom))
        for methode, v in valeurs.items():
            ax.barh(y, v, height=0.33, color=COULEURS_METHODES[methode])
            ax.text(v + 0.012, y, virgule(v), va="center", fontsize=9, color=ENCRE)
            y += 0.36
        y += 0.34
    ax.set_yticks([p for p, _ in reperes], [n for _, n in reperes])
    ax.get_yticklabels()[0].set_fontweight("bold")
    ax.invert_yaxis()
    ax.set(xlim=(0, 0.9), title="F1 sur les couches de test", xticks=[])


def fausses_alertes(ax, lignes: list[dict]) -> None:
    hasard = np.random.default_rng(0)  # léger décalage vertical, pour que les points ne se cachent pas
    for y, (cle, nom) in enumerate(METHODES.items()):
        v = np.array([l[cle]["par_surface_min"][str(SURFACE_MIN_PX)]["fausses_alertes"] for l in lignes])
        ax.scatter(v, y + hasard.uniform(-0.17, 0.17, len(v)), s=62, color=COULEURS_METHODES[nom], edgecolor="white", linewidth=1.2, zorder=3)
        ax.plot([np.median(v)] * 2, [y - 0.3, y + 0.3], color="#191919", linewidth=2, zorder=4)
        ax.text(np.median(v) + 1.5, y - 0.27, f"médiane {virgule(np.median(v), 0 if np.median(v) % 1 == 0 else 1)}", ha="left", va="center", fontsize=9, color=ENCRE)
    ax.axvline(FAUSSES_MAX, color="#c0392b", linewidth=1.5, linestyle=(0, (4, 3)), zorder=2)
    ax.text(FAUSSES_MAX + 1.5, 2.5, "objectif : médiane de 5 au plus", color=ENCRE, fontsize=9, va="center", ha="left")
    ax.set_yticks(range(3), METHODES.values())
    ax.set(ylim=(2.6, -0.6), xlim=(-3, 120), title="Fausses alertes par couche (un point = une couche)")
    ax.grid(axis="x", color="#e6e5e0", linewidth=0.8, zorder=0)


def main() -> None:
    resume = json.loads(RESUME.read_text(encoding="utf-8"))
    fig, axes = plt.subplots(1, 2, figsize=(13.2, 5), layout="constrained", gridspec_kw={"width_ratios": (1, 1.05), "wspace": 0.06})
    scores(axes[0], resume["methodes"])
    fausses_alertes(axes[1], json.loads(PAR_COUCHE.read_text(encoding="utf-8")))
    for ax in axes:
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0, colors=ENCRE)
    traits = [plt.Rectangle((0, 0), 1, 1, color=c) for c in COULEURS_METHODES.values()]
    fig.legend(traits, COULEURS_METHODES, loc="outside lower center", ncols=3, frameon=False)
    fig.savefig(RACINE / "figures" / "08_evaluation.png", dpi=110)


if __name__ == "__main__":
    main()
