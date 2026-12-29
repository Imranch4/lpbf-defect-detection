"""Entraîne le U-Net, tour par tour, puis prédit les couches de test sans calculer leur score.

Usage :
  python src/entrainer_unet.py essai                        deux minutes, pour vérifier que tout marche
  python src/entrainer_unet.py entrainer --sortie DOSSIER   les 5 tours ; reprend après une coupure

Prévu pour Google Colab (carte graphique). Voir notebooks/entrainement_unet.ipynb.
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from mesures import NB_CLASSES, confusion, f1_moyen_defauts, scores_defaut_ou_non, scores_par_classe
from methodes_simples import PRUDENCES, decider, frequences
from preparer import COTE, PAS, Recolleur, coins, extraire, lire_prete
from regles import CLASSES_MODELE, GRAINE
from unet import Reservoir, UNet, perte, poids_classes
from validation import Tour, tours

ITERATIONS, TAILLE_LOT, VITESSE = 3000, 8, 1e-3
VERIFIER_TOUS_LES = 250


@torch.no_grad()
def predire(modele: UNet, photos: np.ndarray, appareil: torch.device, pas: int = PAS, lot: int = 8) -> np.ndarray:
    """Probabilité de chaque classe pour chaque pixel : (7, H, L)."""
    modele.eval()
    recolleur = Recolleur(NB_CLASSES, *photos.shape[1:])
    endroits = coins(*photos.shape[1:], COTE, pas)
    for debut in range(0, len(endroits), lot):
        groupe = endroits[debut : debut + lot]
        entree = torch.from_numpy(np.stack([extraire(photos, c) for c in groupe])).to(appareil)
        with torch.autocast(appareil.type, enabled=appareil.type == "cuda"):
            sorties = modele(entree)
        for carre, coin in zip(sorties.float().softmax(1).cpu().numpy(), groupe):
            recolleur.ajouter(carre, coin)
    return recolleur.resultat()


def confusions_par_prudence(modele, couches, freq, appareil, prudences=PRUDENCES, pas=PAS) -> dict[float, np.ndarray]:
    totaux = {p: np.zeros((NB_CLASSES, NB_CLASSES), np.int64) for p in prudences}
    for photos, masque in couches:
        probas = np.moveaxis(predire(modele, photos, appareil, pas), 0, -1)
        for p in prudences:
            totaux[p] += confusion(masque, decider(probas, freq, p))
    return totaux


def arrondir(scores: dict) -> dict:
    return {k: None if np.isnan(v) else round(float(v), 3) for k, v in scores.items()}


def entrainer_tour(tour: Tour, appareil: torch.device, iterations: int, verifier: int, taille_lot: int = TAILLE_LOT, cote: int = COTE):
    """Apprend sur 3 parties et garde le modèle le meilleur sur la partie de réglage."""
    torch.manual_seed(GRAINE + tour.numero)
    apprendre = [lire_prete(n) for n in tour.apprendre]
    regler = [lire_prete(n) for n in tour.regler]
    freq = np.mean([frequences([m]) for _, m in apprendre], axis=0)
    reservoir = Reservoir(apprendre, appareil, GRAINE + tour.numero, cote)
    modele = UNet().to(appareil)
    poids = poids_classes(freq).to(appareil)
    optimiseur = torch.optim.AdamW(modele.parameters(), lr=VITESSE, weight_decay=1e-4)
    rythme = torch.optim.lr_scheduler.OneCycleLR(optimiseur, max_lr=VITESSE, total_steps=iterations, pct_start=0.1)
    echelle = torch.amp.GradScaler(enabled=appareil.type == "cuda")

    courbe, meilleur, garde, pertes, debut = [], -1.0, None, [], time.time()
    for i in range(1, iterations + 1):
        modele.train()
        x, y = reservoir.lot(taille_lot)
        with torch.autocast(appareil.type, enabled=appareil.type == "cuda"):
            sorties = modele(x)
        valeur = perte(sorties, y, poids)
        optimiseur.zero_grad(set_to_none=True)
        echelle.scale(valeur).backward()
        echelle.step(optimiseur)
        echelle.update()
        rythme.step()
        pertes.append(valeur.item())
        if i % verifier == 0 or i == iterations:
            # Contrôle rapide : carrés moins serrés, prudence 0 et 0,5 seulement.
            essais = confusions_par_prudence(modele, regler, freq, appareil, (0.0, 0.5), pas=448)
            f1 = max(f1_moyen_defauts(t) for t in essais.values())
            courbe.append({"iteration": i, "perte": round(float(np.mean(pertes)), 4), "f1_reglage": round(f1, 4)})
            pertes = []
            print(f"tour {tour.numero}  {i:>5}/{iterations}  perte {courbe[-1]['perte']:.3f}  F1 réglage {f1:.3f}  {time.time() - debut:.0f} s", flush=True)
            if f1 > meilleur:
                meilleur, garde = f1, {k: v.detach().cpu().clone() for k, v in modele.state_dict().items()}
    modele.load_state_dict(garde)
    finales = confusions_par_prudence(modele, regler, freq, appareil)
    prudence = max(finales, key=lambda p: f1_moyen_defauts(finales[p]))
    resume = {
        "tour": tour.numero, "prudence": prudence, "f1_moyen_reglage": round(f1_moyen_defauts(finales[prudence]), 3),
        "iteration_gardee": max(courbe, key=lambda c: c["f1_reglage"])["iteration"],
        "duree_s": round(time.time() - debut), "courbe": courbe, "confusion_reglage": finales[prudence].tolist(),
    }
    return modele, freq, resume


def resumer(resumes: list[dict], sortie: Path, appareil: torch.device) -> None:
    total = sum(np.array(r["confusion_reglage"]) for r in resumes)
    resultat = {
        "appareil": torch.cuda.get_device_name() if appareil.type == "cuda" else "processeur",
        "parametres_du_modele": sum(p.numel() for p in UNet().parameters()),
        "iterations": ITERATIONS, "taille_lot": TAILLE_LOT, "vitesse": VITESSE, "graine": GRAINE,
        "reglage_toutes_couches": {
            "defaut_ou_non": arrondir(scores_defaut_ou_non(total)),
            "f1_moyen_defauts": round(f1_moyen_defauts(total), 3),
            "par_classe": {CLASSES_MODELE[c]: arrondir(s) for c, s in scores_par_classe(total).items()},
        },
        "tours": resumes,
    }
    (sortie / "07_reglage_unet.json").write_text(json.dumps(resultat, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(resultat["reglage_toutes_couches"], ensure_ascii=False, indent=1))


def entrainer(sortie: Path, appareil: torch.device) -> None:
    (sortie / "predictions").mkdir(parents=True, exist_ok=True)
    resumes = []
    for tour in tours():
        fini = sortie / f"tour{tour.numero}.json"
        if fini.exists():
            print(f"tour {tour.numero} déjà fait, on passe", flush=True)
            resumes.append(json.loads(fini.read_text(encoding="utf-8")))
            continue
        modele, freq, resume = entrainer_tour(tour, appareil, ITERATIONS, VERIFIER_TOUS_LES)
        for n in tour.tester:  # prédictions seulement : aucun score de test ici, volontairement
            photos, _ = lire_prete(n)
            masque = decider(np.moveaxis(predire(modele, photos, appareil), 0, -1), freq, resume["prudence"])
            np.savez_compressed(sortie / "predictions" / f"{n:04d}.npz", masque=masque)
        torch.save({"poids": {k: v.cpu() for k, v in modele.state_dict().items()}, "frequences": torch.tensor(freq),
                    "prudence": resume["prudence"]}, sortie / f"unet_tour{tour.numero}.pt")
        fini.write_text(json.dumps(resume), encoding="utf-8")  # écrit en dernier : preuve que le tour est complet
        resumes.append(resume)
    resumer(resumes, sortie, appareil)


def essai(appareil: torch.device) -> None:
    """Petit entraînement sur le tour 1, pour vérifier que la perte baisse."""
    rapide = appareil.type == "cuda"
    _, _, resume = entrainer_tour(tours()[0], appareil, 200 if rapide else 40, 100 if rapide else 40, 8 if rapide else 4, COTE if rapide else 256)
    print("Tout fonctionne." if resume["courbe"] else "Problème : aucune mesure.")


if __name__ == "__main__":
    analyse = argparse.ArgumentParser()
    analyse.add_argument("action", choices=("essai", "entrainer"))
    analyse.add_argument("--sortie", type=Path, default=Path("data/processed/unet"))
    choix = analyse.parse_args()
    machine = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Calcul sur :", torch.cuda.get_device_name() if machine.type == "cuda" else "processeur (lent)")
    essai(machine) if choix.action == "essai" else entrainer(choix.sortie, machine)
