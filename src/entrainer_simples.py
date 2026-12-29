"""Entraîne et règle les méthodes simples, tour par tour.

Usage :
  python src/entrainer_simples.py regler    apprend, règle, écrit les scores des couches de RÉGLAGE
  python src/entrainer_simples.py predire   prédit les couches de TEST et les enregistre, sans calculer de score

Les couches de test ne sont évaluées qu'à la fin du projet, pour les trois méthodes en même temps.
"""
import json
import sys
import time

import joblib
import numpy as np

from donnees import NON_ANNOTE, RACINE, lister_couches
from mesures import NB_CLASSES, confusion, f1_moyen_defauts, scores_defaut_ou_non, scores_par_classe
from methodes_simples import (NOMS_INDICES, PRUDENCES, REGLAGES_OTSU, ReglageOtsu, creer_foret, decider, echantillon,
                              frequences, indices, otsu, probabilites)
from preparer import lire_prete
from regles import CLASSES_MODELE, DEFAUTS, GRAINE
from validation import tours

TRAVAIL = RACINE / "data" / "processed" / "indices"
PREDICTIONS = RACINE / "data" / "processed" / "predictions"
MODELES = RACINE / "models"
RESULTATS = RACINE / "docs" / "resultats" / "06_reglage_simples.json"
PIXELS_PAR_CLASSE = 4000  # par couche
GRILLE = 3  # réglage sur un pixel sur trois dans chaque sens : bien plus rapide, sans biais


def binaire(masque: np.ndarray) -> np.ndarray:
    """Comptes pour « défaut ou non », avec les classes 4 (défaut) et 0 (reste)."""
    return np.where(masque == NON_ANNOTE, NON_ANNOTE, np.isin(masque, DEFAUTS) * DEFAUTS[2]).astype(np.int8)


def preparer_couche(numero: int) -> dict:
    """Calcule une fois pour toutes ce qui sert à chaque tour."""
    photos, masque = lire_prete(numero)
    tableau = indices(photos)
    x, y = echantillon(tableau, masque, PIXELS_PAR_CLASSE, np.random.default_rng([GRAINE, numero]))
    np.save(TRAVAIL / f"{numero:04d}.npy", tableau[::GRILLE, ::GRILLE])
    vrai = binaire(masque)
    return {
        "x": x, "y": y, "masque": masque[::GRILLE, ::GRILLE].copy(), "frequences": frequences([masque]),
        "otsu": np.array([confusion(vrai, otsu(photos, r) * DEFAUTS[2]) for r in REGLAGES_OTSU]),
    }


def arrondir(scores: dict) -> dict:
    return {k: None if np.isnan(v) else round(float(v), 3) for k, v in scores.items()}


def regler() -> None:
    TRAVAIL.mkdir(parents=True, exist_ok=True)
    MODELES.mkdir(exist_ok=True)
    couches = {n: preparer_couche(n) for n in lister_couches()}
    print("indices calculés", flush=True)
    total_otsu = np.zeros((NB_CLASSES, NB_CLASSES), np.int64)
    total_foret = np.zeros_like(total_otsu)
    resultat = {"tours": []}
    importances = []
    for tour in tours():
        # Otsu : la variante est choisie sur les couches d'apprentissage, puis mesurée sur celles de réglage.
        somme = sum(couches[n]["otsu"] for n in tour.apprendre)
        meilleur = int(np.argmax([scores_defaut_ou_non(t)["f1"] for t in somme]))
        otsu_reglage = sum(couches[n]["otsu"][meilleur] for n in tour.regler)
        total_otsu += otsu_reglage

        # Random Forest : apprise sur l'apprentissage, prudence choisie sur le réglage.
        foret = creer_foret().fit(np.concatenate([couches[n]["x"] for n in tour.apprendre]),
                                  np.concatenate([couches[n]["y"] for n in tour.apprendre]))
        importances.append(foret.feature_importances_)
        freq = np.mean([couches[n]["frequences"] for n in tour.apprendre], axis=0)
        essais = {p: np.zeros((NB_CLASSES, NB_CLASSES), np.int64) for p in PRUDENCES}
        for n in tour.regler:
            probas = probabilites(foret, np.load(TRAVAIL / f"{n:04d}.npy"))
            for p in PRUDENCES:
                essais[p] += confusion(couches[n]["masque"], decider(probas, freq, p))
        f1 = {p: f1_moyen_defauts(t) for p, t in essais.items()}
        prudence = max(f1, key=f1.get)
        total_foret += essais[prudence]
        joblib.dump({"foret": foret, "frequences": freq, "prudence": prudence, "otsu": tuple(REGLAGES_OTSU[meilleur])},
                    MODELES / f"simples_tour{tour.numero}.joblib", compress=1)
        resultat["tours"].append({
            "tour": tour.numero, "otsu": REGLAGES_OTSU[meilleur]._asdict(),
            "otsu_defaut_ou_non": arrondir(scores_defaut_ou_non(otsu_reglage)),
            "foret_prudence": prudence, "foret_f1_moyen_par_prudence": arrondir({str(k): v for k, v in f1.items()}),
        })
        print(json.dumps(resultat["tours"][-1], ensure_ascii=False), flush=True)
    resultat["reglage_toutes_couches"] = {
        "otsu_defaut_ou_non": arrondir(scores_defaut_ou_non(total_otsu)),
        "foret_defaut_ou_non": arrondir(scores_defaut_ou_non(total_foret)),
        "foret_f1_moyen_defauts": round(f1_moyen_defauts(total_foret), 3),
        "foret_par_classe": {CLASSES_MODELE[c]: arrondir(s) for c, s in scores_par_classe(total_foret).items()},
    }
    ordre = np.argsort(-np.mean(importances, axis=0))
    resultat["foret_importance_des_indices"] = {NOMS_INDICES[i]: round(float(np.mean(importances, axis=0)[i]), 3) for i in ordre}
    RESULTATS.write_text(json.dumps(resultat, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps({k: v for k, v in resultat.items() if k != "tours"}, ensure_ascii=False, indent=1))


def predire() -> None:
    """Prédictions des couches de test. Aucun score n'est calculé ici, volontairement."""
    for methode in ("otsu", "foret"):
        (PREDICTIONS / methode).mkdir(parents=True, exist_ok=True)
    for tour in tours():
        modele = joblib.load(MODELES / f"simples_tour{tour.numero}.joblib")
        for n in tour.tester:
            photos, _ = lire_prete(n)  # l'annotation est ignorée
            debut = time.perf_counter()
            masque_otsu = otsu(photos, ReglageOtsu(*modele["otsu"]))
            temps_otsu = time.perf_counter() - debut
            debut = time.perf_counter()
            probas = probabilites(modele["foret"], indices(photos))
            masque_foret = decider(probas, modele["frequences"], modele["prudence"])
            temps_foret = time.perf_counter() - debut
            np.savez_compressed(PREDICTIONS / "otsu" / f"{n:04d}.npz", masque=masque_otsu, secondes=temps_otsu)
            np.savez_compressed(PREDICTIONS / "foret" / f"{n:04d}.npz", masque=masque_foret, secondes=temps_foret)
            print(f"tour {tour.numero}, couche {n} : Otsu {temps_otsu:.2f} s, forêt {temps_foret:.0f} s", flush=True)


if __name__ == "__main__":
    {"regler": regler, "predire": predire}[sys.argv[1]]()
