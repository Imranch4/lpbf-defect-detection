"""Figures du U-Net, sur des couches de RÉGLAGE seulement.

Usage :
  python src/figure_unet.py courbes   progression de l'entraînement
  python src/figure_unet.py zones     annotation, Random Forest et U-Net côte à côte (environ 2 min)
"""
import argparse
import json

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.patches import Patch

import figure_simples as simples
from donnees import RACINE
from entrainer_simples import MODELES
from entrainer_unet import predire
from methodes_simples import decider, indices, probabilites
from preparer import COTE, PAS, lire_prete
from regles import CLASSES_MODELE, DEFAUTS
from unet import charger
from validation import tours

RESULTATS = RACINE / "docs" / "resultats"
BLEU, GRIS, ENCRE = "#2a78d6", "#8a8984", "#52514e"


def courbes() -> None:
    unet = json.loads((RESULTATS / "07_reglage_unet.json").read_text(encoding="utf-8"))["tours"]
    foret = json.loads((RESULTATS / "06_reglage_simples.json").read_text(encoding="utf-8"))["tours"]
    fig, axes = plt.subplots(1, 5, figsize=(13.2, 3.3), sharey=True, layout="constrained")
    for ax, tour, simple in zip(axes, unet, foret):
        x, y = [p["iteration"] for p in tour["courbe"]], [p["f1_reglage"] for p in tour["courbe"]]
        repere = max(simple["foret_f1_moyen_par_prudence"].values())
        ax.axhline(repere, color=GRIS, linewidth=1.5, linestyle=(0, (4, 3)))
        ax.plot(x, y, color=BLEU, linewidth=2)
        gardee = x.index(tour["iteration_gardee"])
        ax.plot(x[gardee], y[gardee], "o", color=BLEU, markersize=9, markeredgecolor="white", markeredgewidth=2)
        ax.annotate(f"{y[gardee]:.2f}".replace(".", ","), (x[gardee], y[gardee]), (0, 9), textcoords="offset points", ha="center", color=ENCRE)
        ax.set_title(f"Tour {tour['tour']}", fontsize=11)
        ax.set(xlim=(0, 3150), ylim=(0, 0.7), xticks=[0, 1500, 3000], xlabel="Itérations")
        ax.set_xticklabels(["0", "1 500", "3 000"])
        ax.yaxis.set_major_formatter(lambda v, _: f"{v:.1f}".replace(".", ","))
        ax.grid(axis="y", color="#e6e5e0", linewidth=0.8)
        ax.tick_params(length=0, colors=ENCRE)
        ax.spines[:].set_visible(False)
    axes[0].set_ylabel("F1 moyen des 4 défauts")
    traits = [plt.Line2D([], [], color=BLEU, linewidth=2), plt.Line2D([], [], color=BLEU, marker="o", linestyle=""),
              plt.Line2D([], [], color=GRIS, linewidth=1.5, linestyle=(0, (4, 3)))]
    fig.legend(traits, ["U-Net", "Version gardée", "Random Forest"], loc="outside lower center", ncols=3, frameon=False)
    fig.savefig(RACINE / "figures" / "07_courbes.png", dpi=110)


def predire_zone(modele, photos: np.ndarray, y: int, x: int) -> tuple[np.ndarray, int, int]:
    """Prédit seulement les carrés qui touchent la zone : plus rapide que la couche entière.

    Le résultat est le même, sauf tout près du bord de l'image, où la couche entière a un carré de plus.
    """
    bornes = []
    for debut in (y, x):
        premier = max(0, (debut - COTE) // PAS + 1) * PAS
        dernier = (debut + simples.COTE - 1) // PAS * PAS
        bornes.append((premier, dernier + COTE))
    (haut, bas), (gauche, droite) = bornes
    assert bas <= photos.shape[1] and droite <= photos.shape[2], "zone trop près du bord"
    return predire(modele, photos[:, haut:bas, gauche:droite], torch.device("cpu")), y - haut, x - gauche


def zones() -> None:
    fig, axes = plt.subplots(len(simples.ZONES), 4, figsize=(13.2, 13.9), layout="constrained")
    cote, marge = simples.COTE, simples.MARGE
    for ligne, (numero, y, x, titre) in zip(axes, simples.ZONES):
        tour = next(t for t in tours() if numero in t.regler)
        photos, masque = lire_prete(numero)
        zone = np.s_[y : y + cote, x : x + cote]

        foret = joblib.load(MODELES / f"simples_tour{tour.numero}.joblib")
        haut, gauche = max(0, y - marge), max(0, x - marge)
        probas = probabilites(foret["foret"], indices(photos[:, haut : y + cote + marge, gauche : x + cote + marge]))
        avis_foret = decider(probas, foret["frequences"], foret["prudence"])[y - haut :, x - gauche :][:cote, :cote]

        modele, freq, prudence = charger(MODELES / f"unet_tour{tour.numero}.pt")
        probas, dy, dx = predire_zone(modele, photos, y, x)
        avis_unet = decider(np.moveaxis(probas, 0, -1), freq, prudence)[dy : dy + cote, dx : dx + cote]

        fond = photos[1][zone]
        vues = [simples.poser(fond, masque[zone], {})] + [simples.poser(fond, m, simples.COULEURS) for m in (masque[zone], avis_foret, avis_unet)]
        for ax, vue in zip(ligne, vues):
            ax.imshow(vue, interpolation="nearest")
            ax.set(xticks=[], yticks=[])
        ligne[0].set_ylabel(f"{titre}\n(couche {numero}, tour {tour.numero})", fontsize=11)
        print("couche", numero, "faite", flush=True)
    for ax, titre in zip(axes[0], ("Photo après étalement", "Annotation des experts", "Random Forest", "U-Net")):
        ax.set_title(titre, fontsize=12)
    entrees = [Patch(color=simples.COULEURS[c], label=CLASSES_MODELE[c]) for c in (*DEFAUTS, 6)]
    fig.legend(handles=entrees, loc="outside lower center", ncols=5, frameon=False, fontsize=10, title=simples.SOURCE, title_fontsize=8)
    fig.savefig(RACINE / "figures" / "07_unet.png", dpi=90)


if __name__ == "__main__":
    analyse = argparse.ArgumentParser()
    analyse.add_argument("figure", choices=("courbes", "zones"))
    {"courbes": courbes, "zones": zones}[analyse.parse_args().figure]()
