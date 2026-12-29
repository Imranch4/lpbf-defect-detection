"""Vérifie que ni secret, ni donnée, ni modèle lourd ne peut partir sur GitHub."""
import subprocess
from pathlib import Path

import pytest

from preparer_demo import COUCHES_DEMO

RACINE = Path(__file__).resolve().parent.parent
TAILLE_MAX_MO = 5
# Seules données publiées : les couches de la démonstration, nommées une par une.
DEMO = {f"demo/{d}/{n:04d}.npz" for d in ("couches", "predictions/unet") for n in COUCHES_DEMO}
TAILLE_MAX_DEMO_MO = 7


def fichiers_suivis() -> list[str]:
    r = subprocess.run(["git", "ls-files", "-z"], cwd=RACINE, capture_output=True, text=True, encoding="utf-8", check=True)
    return [f for f in r.stdout.split("\0") if f and (RACINE / f).is_file()]


def est_ignore(chemin: str) -> bool:
    r = subprocess.run(["git", "check-ignore", "-q", "--no-index", chemin], cwd=RACINE)
    assert r.returncode in (0, 1), "git check-ignore n'a pas fonctionné"
    return r.returncode == 0


@pytest.mark.parametrize(
    "chemin",
    [".env", ".env.local", "data/raw/couche.tif", "data/raw/masque.npy", "data/raw/lisezmoi.txt",
     "docs/couche.tif", "models/unet.pt", "notebooks/unet.pth", "src/foret.joblib"],
)
def test_fichier_bloque(chemin):
    assert est_ignore(chemin)


@pytest.mark.parametrize(
    "chemin", ["README.md", "data/README.md", "src/verifier_poste.py", "figures/exemple.png", "notebooks/entrainement.ipynb"]
)
def test_fichier_autorise(chemin):
    assert not est_ignore(chemin)


def test_aucun_fichier_lourd():
    lourds = [f for f in fichiers_suivis()
              if (RACINE / f).stat().st_size > (TAILLE_MAX_DEMO_MO if f in DEMO else TAILLE_MAX_MO) * 1e6]
    assert not lourds, f"Fichiers trop lourds : {lourds}"


def test_seules_donnees_publiees_celles_de_la_demo():
    assert {f for f in fichiers_suivis() if f.endswith((".npz", ".npy", ".tif", ".tiff"))} == DEMO
