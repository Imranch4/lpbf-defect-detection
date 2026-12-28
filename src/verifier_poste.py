"""Vérifie que le PC a tout ce qu'il faut pour le projet.

Usage : python src/verifier_poste.py
"""
import shutil
import subprocess
import sys
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

RACINE = Path(__file__).resolve().parent.parent
DOSSIERS = ["data", "notebooks", "src", "tests", "figures", "docs"]


def lancer(*commande: str) -> str:
    """Renvoie le texte affiché par la commande, ou "" si elle échoue."""
    try:
        r = subprocess.run(commande, capture_output=True, text=True, timeout=30)
    except (OSError, subprocess.TimeoutExpired):
        return ""
    return r.stdout.strip() if r.returncode == 0 else ""


def bibliotheques_attendues() -> dict[str, str]:
    """Lit requirements.txt et renvoie {nom: version}."""
    lignes = (RACINE / "requirements.txt").read_text(encoding="utf-8").splitlines()
    return dict(l.strip().split("==") for l in lignes if "==" in l and not l.startswith("#"))


def version_installee(nom: str) -> str:
    try:
        return version(nom)
    except PackageNotFoundError:
        return "absente"


def main() -> int:
    libre = shutil.disk_usage(RACINE).free / 1e9
    manquants = [d for d in DOSSIERS if not (RACINE / d).is_dir()]
    git = lancer("git", "--version")
    controles = {
        "Python 3.13": (sys.version_info[:2] == (3, 13), sys.version.split()[0]),
        "Git": (bool(git), git),
        "Disque : 10 Go libres": (libre >= 10, f"{libre:.0f} Go"),
        "Dossiers du projet": (not manquants, "manque : " + ", ".join(manquants) if manquants else ""),
    }
    for nom, attendue in bibliotheques_attendues().items():
        installee = version_installee(nom)
        controles[nom] = (installee == attendue, installee)

    for nom, (ok, detail) in controles.items():
        print(f"{'OK    ' if ok else 'MANQUE'}  {nom}  {detail}")

    # Les données arrivent par Globus : leur absence n'est pas une erreur du poste.
    fichiers = [f for f in (RACINE / "data" / "raw").rglob("*") if f.is_file()]
    taille = sum(f.stat().st_size for f in fichiers) / 1e9
    print(f"INFO    data/raw : {len(fichiers)} fichiers, {taille:.2f} Go (annoncé : 201 fichiers, environ 1,44 Go)")
    return 0 if all(ok for ok, _ in controles.values()) else 1


if __name__ == "__main__":
    raise SystemExit(main())
