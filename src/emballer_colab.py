"""Crée le fichier unique à envoyer sur Google Drive pour l'entraînement.

Usage : python src/emballer_colab.py   (après src/preparer.py)
"""
import zipfile

from donnees import GROUPE_DE, RACINE
from preparer import DOSSIER_PRET

ARCHIVE = RACINE / "data" / "processed" / "lpbf_colab.zip"
MODULES = ("donnees", "regles", "preparer", "mesures", "methodes_simples", "validation", "unet", "entrainer_unet")


def main() -> None:
    couches = sorted(DOSSIER_PRET.glob("*.npz"))
    if len(couches) != len(GROUPE_DE):
        raise SystemExit("Il manque des couches préparées : lancer d'abord python src/preparer.py")
    with zipfile.ZipFile(ARCHIVE, "w", zipfile.ZIP_STORED) as z:  # les .npz sont déjà compressés
        for nom in MODULES:
            z.write(RACINE / "src" / f"{nom}.py", f"lpbf/src/{nom}.py")
        for f in couches:
            z.write(f, f"lpbf/data/processed/couches/{f.name}")
    print(f"{ARCHIVE}  ({ARCHIVE.stat().st_size / 1e6:.0f} Mo)")


if __name__ == "__main__":
    main()
