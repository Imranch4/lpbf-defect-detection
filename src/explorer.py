"""Explore les 20 couches laser : classes, tailles, groupes de couches, figures.

Usage : python src/explorer.py   (moins d'une minute)
"""
import json

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LogNorm, LinearSegmentedColormap
from matplotlib.patches import Patch

from donnees import ANOMALIES, CLASSES, GROUPE_DE, GROUPES, NON_ANNOTE, PIECE, RACINE, lire_couche, lister_couches

FIGURES = RACINE / "figures"
RESULTATS = RACINE / "docs" / "resultats" / "02_exploration.json"
SOURCE = "Images : Peregrine v2021-03, Oak Ridge National Laboratory, doi.org/10.13139/ORNLNCCS/1779073"
COULEURS = {-1: "#ffffff", 0: "#dedbd5", 1: "#8c8c8c", 2: "#000000", 3: "#257de0", 4: "#f2a600",
            5: "#e0218a", 6: "#191919", 7: "#ec4647", 8: "#008a17"}
TAILLE_PLAN = 600  # côté des plans réduits, pour comparer les pièces entre couches


def compter_pixels(masque: np.ndarray) -> np.ndarray:
    """Nombre de pixels non annotés, puis de chaque classe 0 à 8."""
    return np.bincount(masque.ravel().astype(int) + 1, minlength=len(CLASSES) + 1)


def tailles_taches(masque: np.ndarray, classe: int) -> np.ndarray:
    """Taille en pixels de chaque tache (pixels de même classe qui se touchent)."""
    _, _, stats, _ = cv2.connectedComponentsWithStats((masque == classe).astype(np.uint8), connectivity=8)
    return stats[1:, cv2.CC_STAT_AREA]  # la ligne 0 est le fond


def hauteurs_trainees(masque: np.ndarray, largeur_min: int = 200) -> np.ndarray:
    """Hauteur en pixels des longues traînées, qui sont horizontales sur ces images."""
    _, _, stats, _ = cv2.connectedComponentsWithStats((masque == 3).astype(np.uint8), connectivity=8)
    return stats[1:][stats[1:, cv2.CC_STAT_WIDTH] > largeur_min, cv2.CC_STAT_HEIGHT]


def plan_pieces(masque: np.ndarray) -> np.ndarray:
    """Carte réduite des endroits où il y a du métal (pièce, gonflement ou surélévation)."""
    metal = np.isin(masque, (PIECE, 5, 7)).astype(np.uint8) * 255
    return cv2.resize(metal, (TAILLE_PLAN, TAILLE_PLAN), interpolation=cv2.INTER_AREA) > 60


def inclusion(a: np.ndarray, b: np.ndarray) -> tuple[float, float]:
    """Part du plus petit plan contenue dans l'autre, et part attendue par hasard."""
    petit, grand = sorted((a, b), key=np.sum)
    return float((petit & grand).sum() / max(1, petit.sum())), float(grand.mean())


def reduire_masque(masque: np.ndarray, cote: int) -> np.ndarray:
    """Réduit un masque sans perdre les anomalies fines, comme les traînées."""
    petit = cv2.resize(masque.astype(np.float32), (cote, cote), interpolation=cv2.INTER_NEAREST).astype(int)
    for classe in (8, 4, 7, 6, 5, 3):
        part = cv2.resize((masque == classe).astype(np.float32), (cote, cote), interpolation=cv2.INTER_AREA)
        petit[part > 0.25] = classe
    return petit


def colorer(masque: np.ndarray) -> np.ndarray:
    palette = np.array([matplotlib.colors.to_rgb(COULEURS[c]) for c in range(NON_ANNOTE, len(CLASSES))])
    return palette[masque.astype(int) + 1]


def legende(classes) -> list[Patch]:
    noms = {NON_ANNOTE: "Non annoté", **CLASSES}
    return [Patch(facecolor=COULEURS[c], edgecolor="#999999", label=noms[c]) for c in classes]


def figure_planche(masques: dict[int, np.ndarray]) -> None:
    fig, axes = plt.subplots(4, 5, figsize=(12.5, 10.9), layout="constrained")
    for ax, (numero, petit) in zip(axes.flat, masques.items()):
        ax.imshow(colorer(petit), interpolation="nearest")
        ax.set_title(f"Couche {numero}  (groupe {GROUPE_DE[numero] + 1})", fontsize=10)
        ax.set(xticks=[], yticks=[])
    fig.legend(handles=legende((-1, 0, 1, 3, 4, 5, 6, 7, 8)), loc="outside lower center", ncols=5, frameon=False, fontsize=10)
    fig.suptitle("Les annotations des 20 couches, réparties en 14 groupes de pièces", fontsize=13)
    fig.savefig(FIGURES / "02_annotations.png", dpi=110)
    plt.close(fig)


def figure_zooms() -> None:
    """Quatre zones agrandies : les deux photos, puis l'annotation posée sur la photo."""
    zones = [  # couche, haut, gauche, côté, titre, photo de fond
        (22, 0, 1450, 420, "Traînée et gonflement", 0),
        (13, 900, 800, 420, "Débris", 0),
        (15, 850, 850, 420, "Étalement incomplet et surélévation", 1),
        (33, 1080, 1100, 420, "Suie et traînées", 1),
    ]
    fig, axes = plt.subplots(4, 3, figsize=(10.5, 14.2), layout="constrained")
    for ligne, (numero, y, x, cote, titre, fond) in zip(axes, zones):
        couche = lire_couche(numero)
        zone = np.s_[y : y + cote, x : x + cote]
        photos, masque = couche.images[(slice(None), *zone)], couche.masque[zone]
        gris = np.repeat(photos[fond][..., None] / 255, 3, axis=2)
        anomalie = np.isin(masque, ANOMALIES)[..., None]
        for ax, vue in zip(ligne, (photos[0], photos[1], np.where(anomalie, 0.35 * gris + 0.65 * colorer(masque), gris))):
            ax.imshow(vue, cmap="gray", vmin=0, vmax=255 if vue.ndim == 2 else None, interpolation="nearest")
            ax.set(xticks=[], yticks=[])
        ligne[0].set_ylabel(f"{titre}\n(couche {numero})", fontsize=11)
    for ax, titre in zip(axes[0], ("Photo après fusion", "Photo après étalement", "Annotation des experts")):
        ax.set_title(titre, fontsize=12)
    fig.legend(handles=legende((3, 4, 5, 6, 7, 8)), loc="outside lower center", ncols=6, frameon=False, fontsize=10,
               title=SOURCE, title_fontsize=8)
    fig.savefig(FIGURES / "02_zooms.png", dpi=110)
    plt.close(fig)


def figure_presence(parts: dict[int, dict[int, float]]) -> None:
    """Tableau coloré : part de chaque anomalie dans chaque couche."""
    couches = list(parts)
    valeurs = np.array([[parts[n][c] for n in couches] for c in ANOMALIES])
    bleu = LinearSegmentedColormap.from_list("bleu", ["#cce3fd", "#84b9f3", "#257de0", "#0e3d7e"])
    bleu.set_bad("#f5f5f5")
    fig, ax = plt.subplots(figsize=(13, 4.3), layout="constrained")
    ax.pcolormesh(np.ma.masked_less(valeurs, 0.005), cmap=bleu, norm=LogNorm(0.005, 20), edgecolors="white", linewidth=2)
    for i, j in np.ndindex(valeurs.shape):
        v = valeurs[i, j]
        texte = "–" if v == 0 else "< 0,01" if v < 0.01 else f"{v:.2f}".replace(".", ",") if v < 1 else f"{v:.1f}".replace(".", ",")
        ax.text(j + 0.5, i + 0.5, texte, ha="center", va="center", fontsize=8.5, color="white" if v > 0.6 else "#191919")
    ax.set_xticks(np.arange(len(couches)) + 0.5, couches)
    ax.set_yticks(np.arange(len(ANOMALIES)) + 0.5, [CLASSES[c] for c in ANOMALIES])
    ax.invert_yaxis()
    ax.tick_params(length=0)
    for bord in ax.spines.values():
        bord.set_visible(False)
    ax.set_xlabel("Numéro de couche")
    ax.set_title("Part de chaque anomalie, en % des pixels annotés de la couche", loc="left", fontsize=12)
    fig.savefig(FIGURES / "02_presence_anomalies.png", dpi=120)
    plt.close(fig)


def main() -> None:
    comptes, plans, reduits, formats = {}, {}, {}, {}
    taches = {c: [] for c in ANOMALIES}
    hauteurs = []
    somme_gris = np.zeros((2, len(CLASSES)))
    for numero in lister_couches():
        couche = lire_couche(numero)
        comptes[numero] = compter_pixels(couche.masque)
        plans[numero] = plan_pieces(couche.masque)
        reduits[numero] = reduire_masque(couche.masque, 465)
        formats[numero] = couche.masque.shape[0]
        hauteurs.extend(hauteurs_trainees(couche.masque).tolist())
        for photo in (0, 1):
            somme_gris[photo] += np.bincount(
                couche.masque.ravel().astype(int) + 1, weights=couche.images[photo].ravel(), minlength=len(CLASSES) + 1)[1:]
        for classe in ANOMALIES:
            taches[classe].extend(tailles_taches(couche.masque, classe).tolist())

    parts = {n: {c: float(100 * k[c + 1] / k[1:].sum()) for c in CLASSES} for n, k in comptes.items()}
    total = sum(comptes.values())
    classes = {}
    for c, nom in CLASSES.items():
        presentes = [n for n, k in comptes.items() if k[c + 1] > 0]
        par_groupe = [sum(int(comptes[n][c + 1]) for n in g) for g in GROUPES]
        tailles = np.array(taches.get(c, []))
        classes[nom] = {
            "part_pixels_annotes_%": round(float(100 * total[c + 1] / total[1:].sum()), 3),
            "couches": presentes,
            "groupes": sum(p > 0 for p in par_groupe),
            "part_du_groupe_principal_%": round(100 * max(par_groupe) / total[c + 1], 1) if total[c + 1] else None,
            "taches": len(tailles) if c in taches else None,
            "taille_mediane_px": float(np.median(tailles)) if len(tailles) else None,
            "taches_moins_de_10_px_%": round(float(100 * (tailles < 10).mean()), 1) if len(tailles) else None,
            "gris_moyen_apres_fusion": round(float(somme_gris[0, c] / total[c + 1]), 1) if total[c + 1] else None,
            "gris_moyen_apres_etalement": round(float(somme_gris[1, c] / total[c + 1]), 1) if total[c + 1] else None,
        }

    numeros = list(plans)
    paires = []
    for i, a in enumerate(numeros):
        for b in numeros[i + 1 :]:
            observee, hasard = inclusion(plans[a], plans[b])
            paires.append({"couches": [a, b], "inclusion": round(observee, 2), "attendue_par_hasard": round(hasard, 2),
                           "meme_groupe": GROUPE_DE[a] == GROUPE_DE[b]})
    paires.sort(key=lambda p: p["attendue_par_hasard"] - p["inclusion"])

    resultat = {
        "couches": numeros,
        "cote_image_px": formats,
        "part_non_annotee_%": {n: round(float(100 * k[0] / k.sum()), 2) for n, k in comptes.items() if k[0] / k.sum() > 0.0001},
        "groupes": [list(g) for g in GROUPES],
        "classes": classes,
        "trainees_de_plus_de_200_px": {"nombre": len(hauteurs), "hauteur_mediane_px": float(np.median(hauteurs))},
        "paires_les_plus_ressemblantes": paires[:12],
    }
    RESULTATS.write_text(json.dumps(resultat, ensure_ascii=False, indent=1), encoding="utf-8")
    figure_planche(reduits)
    figure_presence(parts)
    figure_zooms()
    for nom, r in classes.items():
        print(f"{nom:22} {r['part_pixels_annotes_%']:>7} %  couches {len(r['couches']):>2}  groupes {r['groupes']:>2}  "
              f"groupe principal {r['part_du_groupe_principal_%']} %  taches {r['taches']}  médiane {r['taille_mediane_px']} px  "
              f"<10px {r['taches_moins_de_10_px_%']} %  gris {r['gris_moyen_apres_fusion']} / {r['gris_moyen_apres_etalement']}")


if __name__ == "__main__":
    main()
