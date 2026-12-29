"""Écrit le rapport de 4 pages (docs/rapport.pdf).

Usage : python src/rapport.py   (Windows, avec le navigateur Edge)

Les résultats sont lus dans docs/resultats : aucun n'est recopié à la main.
"""
import json
import re
import subprocess
import tempfile
from pathlib import Path

from donnees import RACINE
from regles import CLASSES_MODELE, DEFAUTS

EDGE = Path(r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe")
SORTIE = RACINE / "docs" / "rapport.pdf"
PAGES = 4


def lire(nom: str) -> dict:
    return json.loads((RACINE / "docs" / "resultats" / f"{nom}.json").read_text(encoding="utf-8"))


def n(valeur: float, decimales: int = 3) -> str:
    return f"{valeur:,.{decimales}f}".replace(",", "\u202f").replace(".", ",")


def pct(valeur: float, decimales: int = 1) -> str:
    return f"{n(100 * valeur, decimales)}\u00a0%"


def typographie(texte: str) -> str:
    """Pas de signe seul en début de ligne, et « U-Net » jamais coupé en deux."""
    for avant, apres in ((" :", "\u00a0:"), (" ;", "\u00a0;"), (" ?", "\u00a0?"), ("« ", "«\u00a0"), (" »", "\u00a0»")):
        texte = texte.replace(avant, apres)
    return texte.replace("U-Net", '<span style="white-space:nowrap">U-Net</span>')


def image(nom: str) -> str:
    return (RACINE / "figures" / nom).as_uri()


STYLE = """
@page { size: A4; margin: 15mm 17mm 15mm 17mm; }
* { box-sizing: border-box; }
body { font: 10.3pt/1.47 "Segoe UI", sans-serif; color: #222; margin: 0; }
h1 { font-size: 20pt; line-height: 1.15; margin: 0 0 1.5mm; }
h2 { font-size: 13pt; margin: 4.6mm 0 1.4mm; color: #1b5aa8; break-after: avoid; }
h3 { font-size: 10.3pt; margin: 2.8mm 0 .6mm; break-after: avoid; }
p { margin: 0 0 1.9mm; } ul, ol { margin: 0 0 1.9mm; padding-left: 5mm; } li { margin-bottom: .7mm; }
.sous { color: #555; margin-bottom: 3.5mm; }
.bref { background: #eef4fc; border-left: 1mm solid #2a78d6; padding: 3mm 4mm 1.6mm; margin-bottom: 3mm; }
.tuiles { display: grid; grid-template-columns: repeat(4, 1fr); gap: 3mm; margin: 0 0 1mm; }
.tuile { border: .3mm solid #d5d4cf; border-radius: 1.5mm; padding: 2mm 2.6mm; }
.tuile b { display: block; font-size: 16pt; line-height: 1.2; } .tuile span { font-size: 8.4pt; color: #555; line-height: 1.3; display: block; }
table { border-collapse: collapse; width: 100%; font-size: 9.5pt; margin: 1mm 0 2.4mm; break-inside: avoid; }
th { text-align: left; border-bottom: .4mm solid #888; padding: .9mm 2mm; font-weight: 600; }
td { border-bottom: .2mm solid #ddd; padding: 1.05mm 2mm; vertical-align: top; } .d { text-align: right; white-space: nowrap; }
figure { margin: 1.5mm 0 2mm; break-inside: avoid; } img { width: 100%; display: block; }
figcaption { font-size: 8.2pt; color: #555; margin-top: .8mm; }
.deux { display: grid; gap: 5mm; } .non { color: #b3261e; font-weight: 600; } .oui { color: #1b7a34; font-weight: 600; }
.page { break-before: page; } .serre { font-size: 9.7pt; line-height: 1.4; } .page > h2:first-child { margin-top: 0; }
ul.sources { list-style: none; padding: 0; } .sources { font-size: 8.2pt; line-height: 1.35; } .sources li { margin-bottom: .4mm; }
"""


def contenu() -> str:
    r, bords, temps, ind = lire("08_evaluation"), lire("08_bords"), lire("08_temps"), lire("09_indicateurs")
    otsu, foret, unet = (r["methodes"][m] for m in ("Otsu", "Random Forest", "U-Net"))
    o, f, u = (m["par_surface_min"]["100"] for m in (otsu, foret, unet))
    duel, secteur, batterie = r["unet_contre_foret"], temps["secteur"]["mediane_s"], temps["batterie"]["mediane_s"]
    score_u, score_f = (ind["comparaison_a_l_annotation"][m]["score_risque"] for m in ("U-Net", "Random Forest"))
    c22 = ind["par_couche"]["22"]
    reglage = lire("07_reglage_unet")["reglage_toutes_couches"]["f1_moyen_defauts"]
    defauts = {CLASSES_MODELE[c]: u["par_classe"][CLASSES_MODELE[c]]["defauts"] for c in DEFAUTS}
    trainees = "Traînée du racleur"
    oui, non = '<span class="oui">Oui</span>', '<span class="non">Non</span>'
    verdict = {k: oui if v else non for k, v in r["objectifs"].items()}
    lignes_f1 = "".join(
        f'<tr><td>{c}</td><td class="d">{defauts[c]}</td><td class="d">{n(foret["par_classe"][c]["f1"])}</td><td class="d">{n(unet["par_classe"][c]["f1"])}</td>'
        f'<td class="d">{f["par_classe"][c]["trouves"]}</td><td class="d">{u["par_classe"][c]["trouves"]}</td></tr>' for c in defauts)

    vus = {trainees: "Ligne fine, dans le sens de déplacement du racleur", "Étalement incomplet": "Zone mal recouverte, à peine plus sombre que la poudre",
           "Pièce qui dépasse": "Métal clair encore visible après l'étalement", "Débris": "Marques souvent sombres, de formes variées"}
    lignes_defauts = "".join(f'<tr><td>{c}</td><td>{vus[c]}</td><td class="d">{k}</td></tr>' for c, k in defauts.items())

    return typographie(f"""<!doctype html><html lang="fr"><head><meta charset="utf-8"><title>Repérer les anomalies d'un lit de poudre, couche par couche</title><style>{STYLE}</style></head><body>
<h1>Repérer les anomalies d'un lit de poudre, couche par couche</h1>
<p class="sous">Un réseau de neurones léger (U-Net) face à des méthodes simples, en fusion laser sur lit de poudre (LPBF)<br>Projet personnel, décembre 2026 · github.com/Imranch4/lpbf-defect-detection</p>

<div class="bref"><p><b>Question.</b> Un U-Net léger repère-t-il les anomalies mieux qu'une méthode simple, et avec combien de fausses alertes par couche ?</p>
<p><b>Réponse.</b> En moyenne oui, mais l'avantage n'est pas assez solide pour le seuil fixé au départ. Le U-Net trouve {pct(u["part_trouves"], 0)} des défauts avec {n(u["fausses_alertes_mediane"], 0)} fausses alertes par couche en médiane. Il peut aider un ingénieur à choisir où regarder d'abord ; il ne peut pas décider seul.</p></div>

<div class="tuiles">
<div class="tuile"><b>{n(unet["f1_moyen_defauts"])}</b><span>F1 moyen des 4 défauts, contre {n(foret["f1_moyen_defauts"])} pour la Random Forest</span></div>
<div class="tuile"><b>{u["trouves"]} / {u["defauts"]}</b><span>défauts trouvés sur 20 couches jamais vues par le modèle</span></div>
<div class="tuile"><b>{n(u["fausses_alertes_mediane"], 0)}</b><span>fausses alertes par couche (médiane), contre {n(f["fausses_alertes_mediane"], 0)} pour la forêt</span></div>
<div class="tuile"><b>{n(secteur["U-Net"], 0)} s</b><span>par couche, sur un PC portable sans carte graphique</span></div>
</div>

<h2>1. Le contexte</h2>
<p>En LPBF, la machine étale une fine couche de poudre métallique avec un racleur, puis un laser fait fondre les zones voulues. Elle recommence jusqu'à la fin de la pièce. Une caméra peut photographier chaque couche après la fusion, puis après l'étalement.</p>
<figure><img src="{image("01_schema_lpbf.png")}" style="margin:auto"></figure>
<p>Repérer ces anomalies à la main demande de regarder chaque photo. L'équipe qui a publié les données a déjà montré qu'un réseau de neurones peut classer chaque pixel d'une couche [2]. Ce projet pose une question plus modeste : avec 20 couches et un ordinateur ordinaire, qu'apporte un réseau léger par rapport à des méthodes plus simples ?</p>
<p>Certaines anomalies visibles annoncent des problèmes. Une pièce qui dépasse de la poudre peut accrocher le racleur et arrêter la fabrication [4]. Une couche de poudre irrégulière rend la fusion instable [3]. Mais l'image ne montre que la surface : une anomalie est une raison de vérifier, pas la preuve d'un défaut interne.</p>

<div class="page"><h2>2. Les données</h2>
<p>Le jeu public <i>Peregrine v2021-03</i> d'Oak Ridge National Laboratory [1] contient 20 couches LPBF en acier 316L, photographiées sur une machine ConceptLaser M2 et annotées pixel par pixel par des experts. Trois constats ont guidé la suite :</p>
<ul><li><b>Les couches ne se suivent pas.</b> Aucune évolution dans le temps n'est donc tracée. Certaines montrent les mêmes pièces : elles forment 14 groupes, à ne jamais séparer.</li>
<li><b>Les défauts sont rares et inégaux.</b> La poudre et les pièces saines couvrent 91 % des pixels. Un seul groupe de couches contient 83 % des pixels « pièce qui dépasse ».</li>
<li><b>Le saut du racleur est absent.</b> Il ne peut être ni appris ni évalué.</li></ul>
<table><tr><th>Défaut recherché</th><th>Ce qu'on voit</th><th class="d">À trouver</th></tr>{lignes_defauts}</table>
<p>La suie est mesurée, mais ne déclenche pas d'alerte, car elle est présente dans toutes les couches.</p>

<h2>3. La méthode</h2>
<p><b>Les règles d'abord.</b> Classes, définition d'un défaut, mesures et objectifs ont été écrits avant le premier entraînement, et n'ont pas changé ensuite. Un défaut couvre au moins 1 mm² environ. Il est <i>trouvé</i> si 20 % de ses pixels sont signalés. Une alerte est <i>fausse</i> si moins de 20 % de ses pixels sont proches d'un vrai défaut.</p>
<figure><img src="{image("05_validation.png")}" style="width:52%;margin:auto"><figcaption>Validation croisée : chaque couche est testée une fois, par un modèle qui ne l'a jamais vue.</figcaption></figure>
<table><tr><th>Méthode</th><th>Principe</th><th>Réglage</th></tr>
<tr><td>Seuil d'Otsu</td><td>Sépare les gris en deux familles. Répond seulement « défaut » ou « normal ».</td><td>18 variantes, choisies sur l'apprentissage</td></tr>
<tr><td>Random Forest</td><td>60 arbres de décision votent pour chaque pixel, à partir de 12 indices : gris, moyennes locales, rugosité, ligne horizontale.</td><td>1 paramètre, sur les couches de réglage</td></tr>
<tr><td>U-Net léger</td><td>Réseau de 1,9 million de paramètres. Il lit les deux photos par carrés de 5 cm et donne une classe à chaque pixel.</td><td>Version et 1 paramètre, sur les couches de réglage</td></tr></table>
<p><b>Préparation des images.</b> Dans chaque photo, le gris de la poudre est ramené à zéro et les faibles contrastes sont renforcés. Les images ne sont pas réduites, car les longues traînées ne font qu'environ 5 pixels de haut.</p>
<p><b>Entraînement du U-Net.</b> La perte, c'est-à-dire l'erreur que le réseau cherche à réduire, combine l'entropie croisée pondérée, qui donne plus de poids aux classes rares, et le Dice, qui juge la forme des zones. Deux carrés sur trois visent un défaut ou de la suie. Les 5 entraînements ont pris 56 minutes sur un GPU gratuit.</p>
<p><b>Mesure principale.</b> Le F1 résume en une note de 0 à 1 les défauts manqués et les pixels signalés à tort. On prend la moyenne des 4 défauts, pour qu'une classe rare compte autant qu'une autre.</p></div>

<div class="page"><h2>4. Les résultats</h2>
<figure><img src="{image("08_evaluation.png")}"><figcaption>Scores sur les couches de test. Otsu ne nomme pas les défauts : il est comparé seulement sur « défaut ou non ».</figcaption></figure>
<table><tr><th rowspan="2">Défaut</th><th class="d" rowspan="2">À trouver</th><th class="d" colspan="2">F1</th><th class="d" colspan="2">Défauts trouvés</th></tr>
<tr><th class="d">Forêt</th><th class="d">U-Net</th><th class="d">Forêt</th><th class="d">U-Net</th></tr>{lignes_f1}
<tr><td><b>Ensemble</b></td><td class="d"><b>{u["defauts"]}</b></td><td class="d"><b>{n(foret["f1_moyen_defauts"])}</b></td><td class="d"><b>{n(unet["f1_moyen_defauts"])}</b></td><td class="d"><b>{f["trouves"]}</b></td><td class="d"><b>{u["trouves"]}</b></td></tr></table>
<p>La forêt trouve un peu plus de défauts ({pct(f["part_trouves"])} contre {pct(u["part_trouves"])}), mais avec {n(f["fausses_alertes"] / u["fausses_alertes"], 1)} fois plus de fausses alertes. Le U-Net est nettement meilleur sur l'étalement incomplet, une grande zone peu contrastée qui demande de voir large. Il est mauvais sur les traînées, qu'il manque presque toutes.</p>
<h3>Objectifs fixés au départ</h3>
<table><tr><th>Objectif</th><th>Résultat du U-Net</th><th>Atteint ?</th></tr>
<tr><td>F1 moyen : au moins 0,05 de plus que la forêt</td><td>+ {n(duel["gain_f1_moyen"])}</td><td>{oui if duel["gain_f1_moyen"] >= 0.05 else non}</td></tr>
<tr><td>Avantage présent dans 95 % des tirages au sort des groupes</td><td>{pct(duel["part_des_tirages_en_faveur_du_unet"])}</td><td>{verdict["1. mieux que la forêt"]}</td></tr>
<tr><td>Au moins 70 % des défauts trouvés</td><td>{pct(u["part_trouves"])}</td><td>{verdict["2a. 70 % des défauts trouvés"]}</td></tr>
<tr><td>Médiane de 5 fausses alertes par couche au plus</td><td>{n(u["fausses_alertes_mediane"], 0)}</td><td>{verdict["2b. médiane de 5 fausses alertes au plus"]}</td></tr>
<tr><td>1 % de la surface signalée à tort au plus</td><td>{pct(u["part_surface_fausse"], 2)}</td><td>{verdict["2c. 1 % de surface signalée à tort au plus"]}</td></tr>
<tr><td>60 secondes par couche au plus</td><td>{n(secteur["U-Net"], 1)} s sur secteur, {n(batterie["U-Net"], 1)} s sur batterie</td><td>{verdict["3. 60 secondes par couche au plus, sur secteur"]}, sur secteur</td></tr></table>
<p><b>Pourquoi l'avantage reste fragile.</b> Pour juger sa solidité, on recalcule l'écart 10 000 fois en tirant au sort les groupes de couches (<i>bootstrap</i>). Le U-Net gagne dans {pct(duel["part_des_tirages_en_faveur_du_unet"])} des cas. Un seul groupe, les couches 20, 21 et 22, porte l'essentiel de l'avance : sans lui, elle tombe de {n(duel["gain_f1_moyen"])} à {n(duel["gain_sans_un_groupe"]["20-21-22"])}. Il faudrait plus de couches pour conclure.</p>
<p><b>Un score de réglage est flatteur.</b> Sur les couches qui ont servi à choisir le modèle, le F1 moyen était de {n(reglage)}. Il est de {n(unet["f1_moyen_defauts"])} sur les couches de test.</p></div>

<div class="page serre"><h2>5. Où le modèle se trompe</h2>
<div class="deux" style="grid-template-columns: 92mm 1fr"><figure style="margin-top:0"><img src="{image("11_exemples.png")}"></figure><div>
<p>Vingt erreurs ont été choisies par une règle fixée à l'avance : les 10 plus grands défauts manqués et les 10 plus grandes fausses alertes. Leurs causes ont été jugées à l'œil, sans expert du procédé.</p>
<p><b>Le bord des images.</b> C'est la cause probable de 8 des 10 plus grandes fausses alertes. Le haut de l'image est plus clair dans les 20 couches. La bande de 1,5 cm le long des bords couvre {n(bords["part_de_la_surface_%"], 0)} % de la surface, mais {n(bords["part_de_la_surface_des_fausses_alertes_%"]["U-Net"], 0)} % de celle signalée à tort.</p>
<p><b>Les traînées du racleur.</b> Le U-Net en trouve {u["par_classe"][trainees]["trouves"]} sur {u["par_classe"][trainees]["defauts"]}, la forêt {f["par_classe"][trainees]["trouves"]}. Elle reçoit un indice conçu pour les lignes horizontales ; le U-Net doit l'apprendre seul.</p>
<p><b>La suie et les débris.</b> Ils se ressemblent, y compris à l'œil. L'accord entre experts n'étant pas connu, une partie de ces erreurs peut venir de l'annotation.</p></div></div>

<h2>6. De la prédiction à la décision</h2>
<p>Chaque défaut reçoit des points : gravité × taille × position. Leur somme donne un <b>score de risque</b> de 0 à 100 par couche. C'est un indicateur construit, pas une probabilité de défaut. Ses poids sont des choix de ce projet ; cinq autres jeux de poids changent peu l'ordre des couches.</p>
<p>Parmi les 5 couches les plus à risque selon les experts, {score_u["en_commun"]} sont aussi dans les 5 premières du U-Net ({score_f["en_commun"]} pour la forêt). Mais la couche 22 obtient {n(c22["U-Net"]["score_risque"], 0)} au lieu de {n(c22["Annotation"]["score_risque"], 0)} : <b>un score bas ne veut pas dire qu'une couche est saine</b>. Un tableau de bord montre les zones par priorité, et l'ingénieur confirme ou rejette chacune.</p>

<div class="deux" style="grid-template-columns: 1fr 1fr"><div><h2>7. Les limites</h2>
<ul><li>20 couches, une machine, un acier : rien ne dit que cela marche ailleurs.</li>
<li>Toutes les couches ont au moins un défaut. Le comportement sur une couche saine est inconnu.</li>
<li>L'étalement incomplet ne compte que {defauts["Étalement incomplet"]} cas.</li>
<li>Un seul entraînement par tour : la part du hasard n'est pas mesurée.</li>
<li>Aucun lien prouvé avec la qualité interne de la pièce.</li></ul></div>
<div><h2>8. La suite</h2>
<ol><li>Corriger l'éclairage avec une image de référence de la machine.</li>
<li>Donner au U-Net un indice pour les lignes horizontales.</li>
<li>Obtenir de nouvelles couches, dont des saines : celles-ci ont déjà servi à analyser les erreurs.</li>
<li>Comparer le score à des contrôles réels, par exemple une tomographie (radiographie en 3D).</li></ol></div></div>

<h2>Sources</h2>
<ul class="sources"><li>[1] Scime, L. et al. <i>Layer-wise Imaging Dataset from Powder Bed Additive Manufacturing Processes for Machine Learning Applications (Peregrine v2021-03)</i>. Oak Ridge National Laboratory. doi.org/10.13139/ORNLNCCS/1779073</li>
<li>[2] Scime, L. et al. (2020). Additive Manufacturing, 36, 101453. doi.org/10.1016/j.addma.2020.101453 (résumé lu)</li>
<li>[3] Hou, Z.-J. et al. (2022). Materials, 15(21), 7598. doi.org/10.3390/ma15217598</li>
<li>[4] Massey, C. E., Saldaña, C. J. (2024). <i>On the Nature of Recoater Damage Powder Spreading Mechanics</i>. Solid Freeform Fabrication Symposium.</li></ul>
<p class="sources">Projet personnel, sans lien officiel avec Oak Ridge National Laboratory.</p></div>
</body></html>""")


def main() -> None:
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as dossier:
        page = Path(dossier) / "rapport.html"
        page.write_text(contenu(), encoding="utf-8")
        subprocess.run([str(EDGE), "--headless", "--disable-gpu", f"--user-data-dir={dossier}/profil", "--no-pdf-header-footer",
                        f"--print-to-pdf={SORTIE}", page.as_uri()], check=True, capture_output=True, timeout=90)
    pages = len(re.findall(rb"/Type\s*/Page\b", SORTIE.read_bytes()))
    print(f"{SORTIE.name} : {pages} pages, {SORTIE.stat().st_size / 1e6:.1f} Mo")
    if pages != PAGES:
        raise SystemExit(f"Le rapport doit faire {PAGES} pages")


if __name__ == "__main__":
    main()
