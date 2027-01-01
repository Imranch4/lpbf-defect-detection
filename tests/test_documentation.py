"""Le README doit dire la même chose que les fichiers de résultats."""
import json
import re

from donnees import RACINE

README = (RACINE / "README.md").read_text(encoding="utf-8")
PERIMETRE = (RACINE / "docs" / "perimetre.md").read_text(encoding="utf-8")


def lire(nom):
    return json.loads((RACINE / "docs" / "resultats" / f"{nom}.json").read_text(encoding="utf-8"))


def fr(valeur, decimales):
    return f"{valeur:.{decimales}f}".replace(".", ",")


def test_chiffres_du_readme():
    r, temps, bords, ind = lire("08_evaluation"), lire("08_temps"), lire("08_bords"), lire("09_indicateurs")
    otsu, foret, unet = (r["methodes"][m] for m in ("Otsu", "Random Forest", "U-Net"))
    o, f, u = (m["par_surface_min"]["100"] for m in (otsu, foret, unet))
    duel, s = r["unet_contre_foret"], temps["secteur"]["mediane_s"]
    attendus = [
        f"| – | {fr(foret['f1_moyen_defauts'], 3)} | **{fr(unet['f1_moyen_defauts'], 3)}** |",
        f"sur {u['defauts']} | {o['trouves']} | **{f['trouves']}** | {u['trouves']} |",
        f"| {fr(o['fausses_alertes_mediane'], 1)} | {f['fausses_alertes_mediane']:.0f} | **{u['fausses_alertes_mediane']:.0f}** |",
        f"| {fr(s['Otsu'], 1)} s | {fr(s['Random Forest'], 1)} s | {fr(s['U-Net'], 1)} s |",
        f"| + {fr(duel['gain_f1_moyen'], 3)} |", f"| {fr(100 * duel['part_des_tirages_en_faveur_du_unet'], 1)} % |",
        f"| {fr(100 * u['part_trouves'], 1)} % |", f"| {fr(100 * u['part_surface_fausse'], 2)} % |",
        f"({fr(temps['batterie']['mediane_s']['U-Net'], 1)} s sur batterie)",
        f"{fr(unet['par_classe']['Étalement incomplet']['f1'], 3)} contre {fr(foret['par_classe']['Étalement incomplet']['f1'], 3)}",
        f"couvre {fr(bords['part_de_la_surface_%'], 1)} % de la surface, mais {fr(bords['part_de_la_surface_des_fausses_alertes_%']['U-Net'], 1)} %",
        "Il en trouve {trouves} sur {defauts}".format(**u["par_classe"]["Traînée du racleur"]) + f", la forêt {f['par_classe']['Traînée du racleur']['trouves']}",
        f"de {fr(duel['gain_f1_moyen'], 3)} à {fr(duel['gain_sans_un_groupe']['20-21-22'], 3)}",
    ]
    absents = [a for a in attendus if a not in README]
    assert not absents, f"Le README ne correspond plus aux résultats : {absents}"
    couche = ind["par_couche"]["22"]
    assert f"obtient {couche['U-Net']['score_risque']:.0f} au lieu de {couche['Annotation']['score_risque']:.0f}" in PERIMETRE


def test_liens_vers_des_fichiers_existants():
    pages = [RACINE / "README.md", RACINE / "data" / "README.md", *(RACINE / "docs").glob("*.md")]
    casses = [(p.name, lien) for p in pages for lien in re.findall(r"\]\(([^)#]+)(?:#[^)]*)?\)", p.read_text(encoding="utf-8"))
              if "://" not in lien and not (p.parent / lien).exists()]
    assert not casses
