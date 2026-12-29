"""Évaluation finale : les trois méthodes sur les couches de TEST.

Usage :
  python src/evaluer.py mesurer       compare chaque prédiction à l'annotation, couche par couche
  python src/evaluer.py resumer       calcule les scores, le bootstrap et vérifie les objectifs
  python src/evaluer.py chronometrer  temps par couche (à lancer sans autre calcul en cours)

Chaque couche a été prédite par un modèle qui ne l'a jamais vue, ni pour apprendre ni pour régler.
Les règles sont fixées dans docs/03_cahier_des_charges.md.
"""
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import joblib
import numpy as np

from donnees import GROUPES, RACINE, lire_couche, lister_couches
from entrainer_simples import MODELES, PREDICTIONS, arrondir, binaire
from mesures import NB_CLASSES, confusion, f1_moyen_defauts, scores_defaut_ou_non, scores_par_classe
from methodes_simples import ReglageOtsu, decider, indices, otsu, probabilites
from preparer import lire_prete, normaliser
from regles import CLASSES_MODELE, DEFAUTS, GRAINE, SURFACE_MIN_PX, juger
from validation import tours

METHODES = {"otsu": "Otsu", "foret": "Random Forest", "unet": "U-Net"}
SURFACES = (50, SURFACE_MIN_PX, 200)
TIRAGES = 10_000
COUCHES_CHRONO = (4, 12, 216)
DOSSIER = RACINE / "docs" / "resultats"
PAR_COUCHE, RESUME, TEMPS = (DOSSIER / f"08_{nom}.json" for nom in ("par_couche", "evaluation", "temps"))

# Objectifs du cahier des charges
GAIN_MIN, CONFIANCE_MIN, TROUVES_MIN, FAUSSES_MAX, SURFACE_MAX, SECONDES_MAX = 0.05, 0.95, 0.70, 5, 0.01, 60


def lire_prediction(methode: str, numero: int) -> np.ndarray:
    with np.load(PREDICTIONS / methode / f"{numero:04d}.npz", allow_pickle=False) as f:
        masque = f["masque"]
    # Otsu répond 0 ou 1 : toutes ses alertes vont dans une seule classe de défaut.
    return masque * DEFAUTS[2] if methode == "otsu" else masque


def mesurer_couche(numero: int) -> dict:
    _, vrai = lire_prete(numero)
    ligne = {"couche": numero, "pixels_annotes": int((vrai >= 0).sum())}
    for methode in METHODES:
        predit = lire_prediction(methode, numero)
        reference = binaire(vrai) if methode == "otsu" else vrai
        ligne[methode] = {"confusion": confusion(reference, predit).tolist(), "par_surface_min": {}}
        for surface_min in SURFACES:
            j = juger(vrai, predit, surface_min)
            classes = j.reels.classes
            ligne[methode]["par_surface_min"][str(surface_min)] = {
                "defauts": len(classes), "trouves": int(j.trouves.sum()), "bien_nommes": int(j.bien_nommes.sum()),
                "alertes": int(j.jugeables.sum()), "fausses_alertes": int(j.fausses.sum()),
                "part_surface_fausse": j.surface_fausse_alerte,
                "par_classe": {CLASSES_MODELE[c]: [int((classes == c).sum()), int(j.trouves[classes == c].sum()),
                                                   int(j.bien_nommes[classes == c].sum())] for c in DEFAUTS},
            }
    print("couche", numero, "mesurée", flush=True)
    return ligne


def mesurer() -> None:
    with ThreadPoolExecutor(3) as fils:
        lignes = list(fils.map(mesurer_couche, lister_couches()))
    PAR_COUCHE.write_text(json.dumps(lignes, ensure_ascii=False), encoding="utf-8")


def f1_moyens(tableaux: np.ndarray) -> np.ndarray:
    """F1 moyen des 4 défauts pour beaucoup de tableaux de confusion à la fois : (n, 7, 7) -> (n,)."""
    d = list(DEFAUTS)
    justes = tableaux[:, d, d]
    reels, signales = tableaux.sum(2)[:, d], tableaux.sum(1)[:, d]
    # Une classe absente du tirage est ignorée, comme dans f1_moyen_defauts.
    f1 = np.where(reels > 0, 2 * justes / np.maximum(reels + signales, 1), np.nan)
    return np.nanmean(f1, axis=1)


def tirages_de_groupes(nombre: int = TIRAGES) -> np.ndarray:
    """(nombre, 14) : combien de fois chaque groupe est tiré, avec remise."""
    n = len(GROUPES)
    return np.random.default_rng(GRAINE).multinomial(n, np.full(n, 1 / n), size=nombre)


def intervalle(valeurs: np.ndarray) -> list[float]:
    """Intervalle qui contient 95 % des tirages."""
    return [round(float(v), 3) for v in np.nanpercentile(valeurs, (2.5, 97.5))]


def resumer() -> None:
    lignes = {l["couche"]: l for l in json.loads(PAR_COUCHE.read_text(encoding="utf-8"))}
    poids = tirages_de_groupes()
    annotes = np.array([l["pixels_annotes"] for l in lignes.values()])
    resultat = {"couches": len(lignes), "groupes": len(GROUPES), "tirages": TIRAGES, "methodes": {}}
    f1_tires, f1_total, f1_sans = {}, {}, {}  # par méthode ; f1_sans : en retirant un groupe à la fois
    for methode, nom in METHODES.items():
        tableaux = {n: np.array(l[methode]["confusion"]) for n, l in lignes.items()}
        total = sum(tableaux.values())
        bilan = {"defaut_ou_non": arrondir(scores_defaut_ou_non(total))}
        if methode != "otsu":
            par_groupe = np.array([sum(tableaux[n] for n in g) for g in GROUPES])
            f1_tires[methode] = f1_moyens(np.tensordot(poids, par_groupe, axes=1))
            f1_total[methode], f1_sans[methode] = f1_moyen_defauts(total), f1_moyens(total - par_groupe)
            bilan |= {
                "f1_moyen_defauts": round(f1_moyen_defauts(total), 3),
                "f1_moyen_defauts_95%": intervalle(f1_tires[methode]),
                "f1_moyen_par_tour": [round(f1_moyen_defauts(sum(tableaux[n] for n in t.tester)), 3) for t in tours()],
                "par_classe": {CLASSES_MODELE[c]: arrondir(s) for c, s in scores_par_classe(total).items()},
                "confusion": total.tolist(),
            }
        bilan["par_surface_min"] = {}
        for surface_min in map(str, SURFACES):
            v = [l[methode]["par_surface_min"][surface_min] for l in lignes.values()]
            somme = {k: sum(x[k] for x in v) for k in ("defauts", "trouves", "bien_nommes", "alertes", "fausses_alertes")}
            fausses = [x["fausses_alertes"] for x in v]
            groupes = np.array([[sum(lignes[n][methode]["par_surface_min"][surface_min][k] for n in g) for k in ("trouves", "defauts")] for g in GROUPES])
            tires = poids @ groupes
            detail = somme | {
                "part_trouves": round(somme["trouves"] / somme["defauts"], 3),
                "part_trouves_95%": intervalle(tires[:, 0] / tires[:, 1]),
                "part_bien_nommes": round(somme["bien_nommes"] / somme["defauts"], 3),
                "fausses_alertes_mediane": float(np.median(fausses)), "fausses_alertes_moyenne": round(float(np.mean(fausses)), 1),
                "fausses_alertes_min_max": [min(fausses), max(fausses)],
                "part_surface_fausse": round(float(np.array([x["part_surface_fausse"] for x in v]) @ annotes / annotes.sum()), 4),
                "par_classe": {CLASSES_MODELE[c]: dict(zip(("defauts", "trouves", "bien_nommes"), np.sum([x["par_classe"][CLASSES_MODELE[c]] for x in v], axis=0).tolist())) for c in DEFAUTS},
            }
            if methode == "otsu":  # Otsu ne nomme pas les défauts
                del detail["bien_nommes"], detail["part_bien_nommes"]
                for c in detail["par_classe"].values():
                    del c["bien_nommes"]
            bilan["par_surface_min"][surface_min] = detail
        resultat["methodes"][nom] = bilan

    ecarts = f1_tires["unet"] - f1_tires["foret"]
    unet = resultat["methodes"]["U-Net"]
    gain, confiance = f1_total["unet"] - f1_total["foret"], float((ecarts > 0).mean())
    regle = unet["par_surface_min"][str(SURFACE_MIN_PX)]
    resultat["unet_contre_foret"] = {"gain_f1_moyen": round(gain, 3), "gain_95%": intervalle(ecarts), "part_des_tirages_en_faveur_du_unet": round(confiance, 4),
                                     "gain_sans_un_groupe": {"-".join(map(str, g)): round(float(e), 3) for g, e in zip(GROUPES, f1_sans["unet"] - f1_sans["foret"])},
                                     "tirages_defavorables_avec_chaque_groupe": {"-".join(map(str, g)): int(n) for g, n in zip(GROUPES, (poids[ecarts <= 0] > 0).sum(0))}}
    resultat["objectifs"] = {
        "1. mieux que la forêt": gain >= GAIN_MIN and confiance >= CONFIANCE_MIN,
        "2a. 70 % des défauts trouvés": regle["part_trouves"] >= TROUVES_MIN,
        "2b. médiane de 5 fausses alertes au plus": regle["fausses_alertes_mediane"] <= FAUSSES_MAX,
        "2c. 1 % de surface signalée à tort au plus": regle["part_surface_fausse"] <= SURFACE_MAX,
    }
    if TEMPS.exists():
        temps = json.loads(TEMPS.read_text(encoding="utf-8"))
        for etat in ("secteur", "batterie"):
            if etat in temps:
                resultat["objectifs"][f"3. 60 secondes par couche au plus, sur {etat}"] = temps[etat]["mediane_s"]["U-Net"] <= SECONDES_MAX
    RESUME.write_text(json.dumps(resultat, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(resultat, ensure_ascii=False, indent=1))


def alimentation() -> str:
    """« secteur » ou « batterie » : sur batterie, Windows ralentit le processeur."""
    import ctypes

    etat = (ctypes.c_ubyte * 12)()
    ctypes.windll.kernel32.GetSystemPowerStatus(etat)
    return {0: "batterie", 1: "secteur"}.get(etat[0], "inconnue")


def chronometrer() -> None:
    """Temps complet : lecture des photos, normalisation, prédiction, masque final."""
    import torch  # ici seulement : les autres commandes n'ont pas besoin de PyTorch

    from entrainer_unet import predire
    from unet import charger

    temps = {nom: {} for nom in METHODES.values()}
    for numero in COUCHES_CHRONO:
        tour = next(t for t in tours() if numero in t.tester)
        simples = joblib.load(MODELES / f"simples_tour{tour.numero}.joblib")
        reseau, freq, prudence = charger(MODELES / f"unet_tour{tour.numero}.pt")
        calculs = {
            "Otsu": lambda p: otsu(p, ReglageOtsu(*simples["otsu"])),
            "Random Forest": lambda p: decider(probabilites(simples["foret"], indices(p)), simples["frequences"], simples["prudence"]),
            "U-Net": lambda p: decider(np.moveaxis(predire(reseau, p, torch.device("cpu")), 0, -1), freq, prudence),
        }
        for nom, calcul in calculs.items():
            debut = time.perf_counter()
            calcul(normaliser(lire_couche(numero).images))
            temps[nom][numero] = round(time.perf_counter() - debut, 1)
            print(f"couche {numero}, {nom} : {temps[nom][numero]} s", flush=True)
    resultat = json.loads(TEMPS.read_text(encoding="utf-8")) if TEMPS.exists() else {"machine": "PC portable, processeur Intel Core i5-13420H, sans carte graphique"}
    resultat[alimentation()] = {"mediane_s": {nom: float(np.median(list(t.values()))) for nom, t in temps.items()}, "secondes": temps}
    TEMPS.write_text(json.dumps(resultat, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(resultat, ensure_ascii=False))


if __name__ == "__main__":
    {"mesurer": mesurer, "resumer": resumer, "chronometrer": chronometrer}[sys.argv[1]]()
