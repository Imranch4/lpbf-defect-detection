"""Choisit 20 erreurs du U-Net selon une règle fixée à l'avance, puis les met en images.

Usage :
  python src/analyser_erreurs.py choisir   écrit la liste dans docs/resultats/08_erreurs.json
  python src/analyser_erreurs.py figures   figures/08_defauts_manques.png et 08_fausses_alertes.png
  python src/analyser_erreurs.py bords     part des fausses alertes au bord de l'image, et éclairage du haut de l'image

Règle : les 10 plus grands défauts manqués et les 10 plus grandes fausses alertes,
avec 2 erreurs de chaque type par couche au plus.
"""
import json
import sys
from concurrent.futures import ThreadPoolExecutor

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Patch, Rectangle

from donnees import RACINE, lister_couches
from evaluer import DOSSIER, lire_prediction
from figure_simples import COULEURS, SOURCE, poser
from preparer import lire_prete
from regles import CLASSES_MODELE, DEFAUTS, TOLERANCE_PX, Defauts, _agrandir, juger

ERREURS, BORDS = DOSSIER / "08_erreurs.json", DOSSIER / "08_bords.json"
BANDE = 150  # largeur du bord étudié, en pixels (environ 1,5 cm)
PAR_TYPE, PAR_COUCHE_MAX = 10, 2
COTE_MIN = 260  # côté minimal d'une vignette, en pixels
SANS, AVEC = "defauts_manques", "fausses_alertes"


def decrire(numero: int, defauts: Defauts, i: int, parts: np.ndarray, autre: np.ndarray) -> dict:
    """Où est l'erreur, sa taille, et ce que dit l'autre masque au même endroit."""
    ici = defauts.etiquettes == i + 1
    y, x = np.flatnonzero(ici.any(1)), np.flatnonzero(ici.any(0))
    valeurs, comptes = np.unique(autre[ici], return_counts=True)
    return {
        "couche": numero, "classe": CLASSES_MODELE[int(defauts.classes[i])], "surface_px": int(defauts.surfaces[i]),
        "part": round(float(parts[i]), 3), "cadre": [int(y[0]), int(y[-1]) + 1, int(x[0]), int(x[-1]) + 1],
        "autre_avis_%": {CLASSES_MODELE.get(int(v), "Non annoté"): round(100 * int(c) / int(comptes.sum())) for v, c in zip(valeurs, comptes)},
    }


def erreurs_couche(numero: int) -> dict[str, list[dict]]:
    _, vrai = lire_prete(numero)
    predit = lire_prediction("unet", numero)
    j = juger(vrai, predit)
    resultat = {}
    for nom, defauts, faux, parts, autre in ((SANS, j.reels, ~j.trouves, j.part_trouvee, predit), (AVEC, j.signales, j.fausses, j.part_juste, vrai)):
        indices = np.flatnonzero(faux)
        plus_grandes = indices[np.argsort(-defauts.surfaces[indices], kind="stable")][:PAR_COUCHE_MAX]
        resultat[nom] = [decrire(numero, defauts, i, parts, autre) for i in plus_grandes]
    return resultat


def choisir() -> None:
    with ThreadPoolExecutor(3) as fils:
        par_couche = list(fils.map(erreurs_couche, lister_couches()))
    choix = {nom: sorted((e for c in par_couche for e in c[nom]), key=lambda e: -e["surface_px"])[:PAR_TYPE] for nom in (SANS, AVEC)}
    ERREURS.write_text(json.dumps(choix, ensure_ascii=False, indent=1), encoding="utf-8")
    for nom, liste in choix.items():
        print(nom)
        for i, e in enumerate(liste, 1):
            print(" ", i, e)


def fenetre(cadre: list[int], forme: tuple[int, int]) -> tuple[int, int, int]:
    """Carré centré sur l'erreur, un peu plus grand qu'elle, et qui reste dans l'image."""
    haut, bas, gauche, droite = cadre
    cote = min(max(COTE_MIN, int(1.25 * max(bas - haut, droite - gauche))), *forme)
    y, x = (int(np.clip((a + b - cote) // 2, 0, t - cote)) for a, b, t in ((haut, bas, forme[0]), (gauche, droite, forme[1])))
    return y, x, cote


def figure(nom: str, titre: str, fichier: str) -> None:
    erreurs = json.loads(ERREURS.read_text(encoding="utf-8"))[nom]
    fig, axes = plt.subplots(5, 8, figsize=(16, 11.6), layout="constrained")
    for k, e in enumerate(erreurs):
        ligne = axes[k % 5, 4 * (k // 5) : 4 * (k // 5) + 4]
        photos, vrai = lire_prete(e["couche"])
        y, x, cote = fenetre(e["cadre"], vrai.shape)
        zone = np.s_[y : y + cote, x : x + cote]
        predit = lire_prediction("unet", e["couche"])[zone]
        vues = [poser(photos[0][zone], predit, {}), poser(photos[1][zone], predit, {}), poser(photos[1][zone], vrai[zone], COULEURS), poser(photos[1][zone], predit, COULEURS)]
        for ax, vue in zip(ligne, vues):
            ax.imshow(vue, interpolation="nearest" if cote < 400 else "antialiased")
            haut, bas, gauche, droite = e["cadre"]
            ax.add_patch(Rectangle((gauche - x - 3, haut - y - 3), droite - gauche + 6, bas - haut + 6, fill=False, edgecolor="#ff4fd8", linewidth=1.4))
            ax.set(xticks=[], yticks=[], xlim=(0, cote), ylim=(cote, 0))
        ligne[0].set_ylabel(f"{k + 1}. {e['classe']}\ncouche {e['couche']}, {cote / 100:.1f} cm".replace(".", ",").replace(",", ".", 1), fontsize=9)
    for debut in (0, 4):
        for ax, t in zip(axes[0, debut:], ("Après fusion", "Après étalement", "Annotation", "U-Net")):
            ax.set_title(t, fontsize=10)
    fig.suptitle(f"{titre} (encadrés en rose)", fontsize=13)
    entrees = [Patch(color=COULEURS[c], label=CLASSES_MODELE[c]) for c in (*DEFAUTS, 6)]
    fig.legend(handles=entrees, loc="outside lower center", ncols=5, frameon=False, title=SOURCE, title_fontsize=8)
    fig.savefig(RACINE / "figures" / fichier, dpi=85)
    plt.close(fig)


def figures() -> None:
    figure(SANS, "Les 10 plus grands défauts manqués par le U-Net", "08_defauts_manques.png")
    figure(AVEC, "Les 10 plus grandes fausses alertes du U-Net", "08_fausses_alertes.png")


def bords_couche(numero: int) -> dict:
    photos, vrai = lire_prete(numero)
    bord, haut, centre = (np.zeros(vrai.shape, bool) for _ in range(3))
    bord[:] = True
    bord[BANDE:-BANDE, BANDE:-BANDE] = False
    haut[:BANDE], centre[600:-600, 600:-600] = True, True
    annotes, poudre = vrai >= 0, vrai == 0
    loin = annotes & ~_agrandir(np.isin(vrai, DEFAUTS), TOLERANCE_PX).astype(bool)
    ligne = {"couche": numero, "annotes": [int((annotes & bord).sum()), int(annotes.sum())]}
    for methode in ("foret", "unet"):
        faux = np.isin(lire_prediction(methode, numero), DEFAUTS) & loin
        ligne[methode] = [int((faux & bord).sum()), int(faux.sum())]
    # 0 = gris habituel de la poudre ; positif = plus clair, négatif = plus sombre
    ligne["poudre_haut_puis_centre"] = [round(float(np.median(photos[1][poudre & z])), 2) for z in (haut, centre)]
    return ligne


def bords() -> None:
    with ThreadPoolExecutor(2) as fils:
        lignes = list(fils.map(bords_couche, lister_couches()))
    parts = {k: round(100 * sum(l[k][0] for l in lignes) / sum(l[k][1] for l in lignes), 1) for k in ("annotes", "foret", "unet")}
    resultat = {
        "bande_px": BANDE, "part_de_la_surface_%": parts["annotes"],
        "part_de_la_surface_des_fausses_alertes_%": {"Random Forest": parts["foret"], "U-Net": parts["unet"]},
        "couches_plus_claires_en_haut": sum(l["poudre_haut_puis_centre"][0] > l["poudre_haut_puis_centre"][1] for l in lignes),
        "poudre_haut_puis_centre": {l["couche"]: l["poudre_haut_puis_centre"] for l in lignes},
    }
    BORDS.write_text(json.dumps(resultat, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(resultat, ensure_ascii=False))


if __name__ == "__main__":
    {"choisir": choisir, "figures": figures, "bords": bords}[sys.argv[1]]()
