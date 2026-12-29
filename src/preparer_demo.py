"""Copie dans demo/ les 5 couches fournies avec la démonstration en ligne.

Usage : python src/preparer_demo.py

Les fichiers sont ceux de data/processed, sans aucune modification : la page en ligne montre
donc les mêmes chiffres que le rapport.
"""
import shutil

from donnees import RACINE

DEMO = RACINE / "demo"
# Une réussite, mais aussi les principaux échecs : la démonstration ne doit pas être flatteuse.
COUCHES_DEMO = {
    13: "score de risque le plus haut",
    15: "réussite : étalement incomplet bien repéré",
    17: "fausses alertes au bord de l'image, trop éclairé",
    22: "score bien trop bas : le U-Net manque presque tous les défauts",
    33: "traînées fines du racleur manquées",
}


def main() -> None:
    for dossier in ("couches", "predictions/unet"):
        (DEMO / dossier).mkdir(parents=True, exist_ok=True)
        for numero in COUCHES_DEMO:
            shutil.copyfile(RACINE / "data" / "processed" / dossier / f"{numero:04d}.npz", DEMO / dossier / f"{numero:04d}.npz")
    taille = sum(f.stat().st_size for f in DEMO.rglob("*.npz")) / 1e6
    print(f"demo : {len(COUCHES_DEMO)} couches, {taille:.0f} Mo")


if __name__ == "__main__":
    main()
