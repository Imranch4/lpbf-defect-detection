"""Tableau de bord : quelle couche regarder d'abord, et quelles zones vérifier.

Usage : streamlit run src/tableau_de_bord.py

L'outil propose des zones, l'humain décide. Les prédictions affichées viennent des tours de
test : aucun modèle n'a vu la couche qu'il analyse ici.
"""
import json
import math

import pandas as pd
import streamlit as st

from affichage import COULEURS, charger_couche, colorer, couches_disponibles, decrire_zone, dossier_donnees, encadrer, reduire, vue_zone
from indicateurs import RESULTATS
from regles import CLASSES_MODELE

DECISIONS = ("À vérifier", "Défaut confirmé", "Fausse alerte", "Je ne sais pas")
PHOTOS = {"Après étalement": 1, "Après fusion": 0}

st.set_page_config(page_title="Lit de poudre : zones à vérifier", page_icon=":material/layers:", layout="wide")


def nombre(valeur: float, decimales: int = 1) -> str:
    """Écriture française : espace pour les milliers, virgule pour les décimales. 76,5 s'arrondit à 77."""
    valeur = math.floor(valeur * 10**decimales + 0.5) / 10**decimales
    return f"{valeur:,.{decimales}f}".replace(",", "\u202f").replace(".", ",")


@st.cache_resource(max_entries=4, show_spinner="Lecture de la couche…")
def couche_en_memoire(dossier: str, numero: int):
    return charger_couche(numero)


@st.cache_data(max_entries=24, show_spinner=False)
def image_en_memoire(dossier: str, numero: int, photo: int, source: str | None, classes: tuple[int, ...]):
    """Évite de recolorer 5 millions de pixels à chaque clic."""
    couche = couche_en_memoire(dossier, numero)
    return reduire(colorer(couche.photos[photo], getattr(couche, source) if source else None, classes))


@st.cache_data
def scores_par_couche() -> dict[int, dict]:
    contenu = json.loads(RESULTATS.read_text(encoding="utf-8"))["par_couche"]
    return {int(n): v for n, v in contenu.items()}


def noter(cle: tuple[int, int], champ: str, widget: str) -> None:
    """Garde la réponse, même quand on passe à une autre zone ou à une autre couche."""
    st.session_state.reponses.setdefault(cle, {})[champ] = st.session_state[widget]


def legende(classes: list[int]) -> None:
    puces = "".join(
        f'<span style="display:inline-flex;align-items:center;margin-right:1.2rem">'
        f'<span style="width:.8rem;height:.8rem;border-radius:2px;background:{COULEURS[c]};margin-right:.4rem"></span>{CLASSES_MODELE[c]}</span>'
        for c in classes)
    st.markdown(f'<div style="font-size:.9rem">{puces}</div>', unsafe_allow_html=True)


def barre_laterale(couches: list[int], scores: dict[int, dict]):
    with st.sidebar:
        st.header("Réglages")
        ordre = sorted(couches, key=lambda n: -scores.get(n, {}).get("U-Net", {}).get("score_risque", -1))
        if len(couches) < len(scores):
            st.caption(f"Démonstration : {len(couches)} couches sur {len(scores)}, choisies pour montrer des réussites et des échecs.")
        numero = st.selectbox("Couche, du score le plus haut au plus bas", ordre, key="couche",
                              format_func=lambda n: f"Couche {n} (score {nombre(scores[n]['U-Net']['score_risque'], 0)})" if n in scores else f"Couche {n}")
        photo = PHOTOS[st.radio("Photo", PHOTOS, key="photo", help="La machine prend deux photos par couche : après la fusion au laser, puis après l'étalement de la poudre suivante.")]
        classes = st.multiselect("Types affichés", list(COULEURS), default=list(COULEURS), format_func=CLASSES_MODELE.get, key="classes")
        combien = st.slider("Nombre de zones à vérifier", 3, 30, 10, key="combien")
        avec_annotation = st.toggle("Comparer à l'annotation des experts", value=True, key="annotation",
                                    help="En fabrication, cette annotation n'existe pas : désactivez-la pour voir l'outil comme un ingénieur le verrait.")
    return numero, photo, classes, combien, avec_annotation


def montrer_indicateurs(couche, avec_annotation: bool) -> None:
    unet, experts = couche.bilan_unet, couche.bilan_annotation
    cases = [
        ("Score de risque", "score_risque", 0, "", "De 0 à 100. Indicateur construit à partir de la gravité, de la taille et de la position des défauts. Ce n'est pas une probabilité."),
        ("Surface anormale", "surface_anormale_%", 1, " %", "Part de la couche classée dans un des 4 types de défaut."),
        ("Défauts signalés", "nombre_defauts", 0, "", "Au moins 1 mm² ; les taches proches comptent pour un seul défaut."),
        ("Plus grand défaut", "plus_grand_mm2", 0, " mm²", "Un pixel mesure environ 0,1 mm."),
        ("Suie", "suie_%", 1, " %", "Mesurée, mais absente du score."),
    ]
    for colonne, (titre, cle, decimales, unite, aide) in zip(st.columns(len(cases)), cases):
        reel = f"Experts : {nombre(experts[cle], decimales)}{unite}" if avec_annotation else None
        colonne.metric(titre, f"{nombre(unet[cle], decimales)}{unite}", reel, delta_color="off", delta_arrow="off", help=aide, border=True)
    st.caption("Un score bas ne veut pas dire que la couche est saine : l'outil dit par où commencer, pas ce qu'on peut ignorer.")


def montrer_couche(couche, numero: int, photo: int, classes: list[int], combien: int, avec_annotation: bool, choisie: int) -> None:
    vues = [("Photo", None)] + [("Annotation des experts", "vrai")] * avec_annotation + [("U-Net et zones à vérifier", "predit")]
    for colonne, (titre, source) in zip(st.columns(len(vues)), vues):
        image = image_en_memoire(str(dossier_donnees()), numero, photo, source, tuple(classes))
        if source == "predit":
            image = encadrer(image, couche.vrai.shape[0], couche.zones[:combien], choisie)
        colonne.markdown(f"**{titre}**")
        colonne.image(image, width="stretch")
    legende(classes)
    if (couche.vrai < 0).mean() > 0.01:
        st.caption("Les parties assombries n'ont pas été annotées par les experts : elles ne sont ni analysées ni comptées ici.")
    if avec_annotation:
        fausses = couche.verdicts.count("Fausse alerte")
        st.markdown(f"Selon les experts, le U-Net trouve **{couche.trouves} défaut{'s' if couche.trouves > 1 else ''} sur {couche.a_trouver}** et donne **{fausses} fausse{'s' if fausses > 1 else ''} alerte{'s' if fausses > 1 else ''}**.")


def montrer_zone(couche, numero: int, i: int, classes: list[int], avec_annotation: bool) -> None:
    zone, d = couche.zones[i], decrire_zone(couche.zones[i])
    vues = [("Après fusion", couche.photos[0], None), ("Après étalement", couche.photos[1], None), ("U-Net", couche.photos[1], couche.predit)]
    if avec_annotation:
        vues.append(("Annotation des experts", couche.photos[1], couche.vrai))
    *images, droite = st.columns([1] * len(vues) + [1.15])
    for colonne, (titre, fond, masque) in zip(images, vues):
        colonne.markdown(f"**{titre}**")
        colonne.image(vue_zone(fond, masque, zone, classes), width="stretch")
    with droite:
        st.markdown(f"**{d['Type']}**, {nombre(d['Surface (mm²)'])} mm², {d['Points']} points sur 18")
        st.caption(f"{'À 2 mm ou moins d’une pièce' if zone.pres_d_une_piece else 'Loin des pièces'}. "
                   f"À {nombre(d['Depuis la gauche (cm)'])} cm de la gauche et {nombre(d['Depuis le haut (cm)'])} cm du haut.")
        if avec_annotation:
            st.caption(f"Selon les experts : {couche.verdicts[i].lower()}.")
        cle = (numero, i)
        reponse = st.session_state.reponses.get(cle, {})
        w1, w2 = f"decision_{numero}_{i}", f"remarque_{numero}_{i}"
        st.radio("Votre décision", DECISIONS, index=DECISIONS.index(reponse.get("decision", DECISIONS[0])), key=w1, on_change=noter, args=(cle, "decision", w1))
        st.text_input("Remarque", value=reponse.get("remarque", ""), key=w2, max_chars=200, on_change=noter, args=(cle, "remarque", w2))


def tableau_des_zones(couche, numero: int, combien: int, avec_annotation: bool) -> pd.DataFrame:
    lignes = []
    for i, zone in enumerate(couche.zones[:combien]):
        reponse = st.session_state.reponses.get((numero, i), {})
        ligne = {"Zone": i + 1} | decrire_zone(zone)
        if avec_annotation:
            ligne["Selon les experts"] = couche.verdicts[i]
        lignes.append(ligne | {"Décision": reponse.get("decision", DECISIONS[0]), "Remarque": reponse.get("remarque", "")})
    return pd.DataFrame(lignes)


def onglet_couche(couche, numero: int, photo: int, classes: list[int], combien: int, avec_annotation: bool) -> None:
    montrer_indicateurs(couche, avec_annotation)
    total = min(combien, len(couche.zones))
    cle_zone = f"zone_{numero}"
    choisie = min(st.session_state.get(cle_zone, 0), max(total - 1, 0))
    montrer_couche(couche, numero, photo, classes, combien, avec_annotation, choisie)

    st.subheader("Zones à vérifier, de la plus à la moins prioritaire")
    if not total:
        st.info("Le U-Net ne signale aucun défaut d'au moins 1 mm² sur cette couche. Elle peut quand même en contenir.")
        return
    if total < len(couche.zones):
        st.caption(f"{total} zones affichées sur {len(couche.zones)}. Le réglage est dans la barre de gauche.")
    st.session_state[cle_zone] = choisie
    gauche, milieu, _ = st.columns([2, 1, 3], vertical_alignment="bottom")
    choix = gauche.selectbox("Zone à regarder", range(total), key=cle_zone, format_func=lambda i: f"{i + 1}. {CLASSES_MODELE[couche.zones[i].classe]}, {nombre(couche.zones[i].surface_mm2)} mm²")
    milieu.button("Zone suivante", disabled=choix >= total - 1, on_click=lambda: st.session_state.update({cle_zone: choix + 1}), width="stretch")
    montrer_zone(couche, numero, choix, classes, avec_annotation)

    tableau = tableau_des_zones(couche, numero, combien, avec_annotation)
    colonnes = {c: st.column_config.NumberColumn(format="localized") for c in ("Surface (mm²)", "Depuis la gauche (cm)", "Depuis le haut (cm)")}
    st.dataframe(tableau, hide_index=True, width="stretch", column_config=colonnes | {"Type": st.column_config.TextColumn(width="medium")})
    st.download_button("Télécharger ce tableau (CSV)", tableau.to_csv(index=False, sep=";", decimal=",").encode("utf-8-sig"),
                       file_name=f"couche_{numero}_zones.csv", mime="text/csv")
    st.caption("Vos décisions restent sur cette page : elles disparaissent si vous la fermez. Téléchargez le tableau pour les garder.")


def onglet_toutes(scores: dict[int, dict], avec_annotation: bool) -> None:
    st.markdown("Les couches sont triées par score de risque du U-Net. Elles **ne se suivent pas** et viennent de pièces différentes : ce n'est pas une évolution dans le temps.")
    lignes = []
    for n in sorted(scores, key=lambda n: -scores[n]["U-Net"]["score_risque"]):
        u, a = scores[n]["U-Net"], scores[n]["Annotation"]
        ligne = {"Couche": n, "Score du U-Net": u["score_risque"]}
        if avec_annotation:
            ligne["Score des experts"] = a["score_risque"]
        lignes.append(ligne | {"Surface anormale (%)": round(u["surface_anormale_%"], 1), "Défauts signalés": u["nombre_defauts"], "Près d'une pièce": u["defauts_pres_d_une_piece"], "Plus grand (mm²)": round(u["plus_grand_mm2"])})
    barre = lambda titre: st.column_config.ProgressColumn(titre, min_value=0, max_value=100, format="%.0f")  # noqa: E731
    st.dataframe(pd.DataFrame(lignes), hide_index=True, width="stretch", height=35 * (len(lignes) + 1) + 3,
                 column_config={"Score du U-Net": barre("Score du U-Net"), "Score des experts": barre("Score des experts"), "Surface anormale (%)": st.column_config.NumberColumn(format="localized"), "Plus grand (mm²)": st.column_config.NumberColumn(format="localized")})


def onglet_aide() -> None:
    st.markdown("""
**À quoi sert cet outil ?** À aider un ingénieur à choisir les zones à vérifier sur une couche de poudre. Il propose, l'humain décide.

**Comment lire le score ?** Chaque défaut vaut des points : gravité × taille × position. Le score les additionne et les ramène entre 0 et 100. Les poids sont des choix de ce projet, et le score n'est pas une probabilité.

**Ce que le U-Net fait mal**, mesuré sur 20 couches qu'il n'avait jamais vues :
- il manque presque toutes les traînées du racleur : 13 trouvées sur 92 ;
- il se trompe au bord des images, où l'éclairage change ;
- il confond parfois la suie et les débris ;
- il donne 11 fausses alertes par couche en médiane.

**Limites** : une seule machine, un seul acier, 20 couches. Aucun lien n'est prouvé entre ces images et la qualité interne de la pièce.
""")


def main() -> None:
    st.title("Quelles zones vérifier sur cette couche ?")
    st.markdown("Un réseau de neurones léger (U-Net) analyse les deux photos d'une couche de poudre et propose des zones à vérifier. **Il propose, vous décidez.**")
    couches = couches_disponibles()
    if not couches:
        st.error(f"Aucune couche trouvée dans « {dossier_donnees()} ».")
        st.markdown("Les images ne sont pas fournies avec le code. Pour les préparer, suivez `data/README.md`, puis `docs/07_unet.md`.")
        st.stop()
    st.session_state.setdefault("reponses", {})
    scores = scores_par_couche()
    numero, photo, classes, combien, avec_annotation = barre_laterale(couches, scores)
    une, toutes, aide = st.tabs(["Une couche", "Toutes les couches", "Aide et limites"])
    with une:
        onglet_couche(couche_en_memoire(str(dossier_donnees()), numero), numero, photo, classes, combien, avec_annotation)
    with toutes:
        onglet_toutes(scores, avec_annotation)
    with aide:
        onglet_aide()
    st.divider()
    st.caption("Images : Peregrine v2021-03, Oak Ridge National Laboratory, doi.org/10.13139/ORNLNCCS/1779073. Contraste renforcé pour l'affichage. Projet personnel, sans lien officiel avec Oak Ridge National Laboratory.")


main()
