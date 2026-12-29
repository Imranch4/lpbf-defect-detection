"""Teste le tableau de bord sur deux couches inventées, sans les vraies images."""
from pathlib import Path

import numpy as np
import pytest
from streamlit.testing.v1 import AppTest

import affichage
from donnees import NON_ANNOTE

PAGE = Path(affichage.__file__).with_name("tableau_de_bord.py")


@pytest.fixture
def donnees(tmp_path, monkeypatch):
    """Couche 13 : une vraie alerte et une fausse. Couche 4 : rien de signalé."""
    (tmp_path / "couches").mkdir()
    (tmp_path / "predictions" / "unet").mkdir(parents=True)
    photos = np.random.default_rng(0).integers(85, 100, (2, 600, 600), dtype=np.uint8)
    vrai, predit = np.zeros((600, 600), np.int8), np.zeros((600, 600), np.uint8)
    vrai[100:200, 100:200] = predit[100:200, 100:200] = 1
    vrai[210:240, 100:140] = predit[210:240, 100:140] = 5  # débris bien trouvé, près de la pièce
    vrai[450:455, 50:350] = 2  # traînée manquée
    predit[400:420, 400:420] = 3  # fausse alerte
    vrai[:, 560:] = NON_ANNOTE
    for numero, prediction in ((13, predit), (4, np.zeros_like(predit))):
        np.savez(tmp_path / "couches" / f"{numero:04d}.npz", photos=photos, masque=vrai)
        np.savez(tmp_path / "predictions" / "unet" / f"{numero:04d}.npz", masque=prediction)
    monkeypatch.setenv("LPBF_DONNEES", str(tmp_path))
    return tmp_path


def ouvrir():
    page = AppTest.from_file(str(PAGE), default_timeout=90).run()
    assert not page.exception
    return page


def test_couche_chargee_et_jugee(donnees):
    assert affichage.couches_disponibles() == [4, 13]
    couche = affichage.charger_couche(13)
    assert [z.classe for z in couche.zones] == [5, 3] and couche.verdicts == ["Juste", "Fausse alerte"]
    assert (couche.trouves, couche.a_trouver) == (1, 2)


def test_images_colorees(donnees):
    couche = affichage.charger_couche(13)
    avant = couche.photos.copy()
    image = affichage.colorer(couche.photos[1], couche.vrai, (5,))
    assert image[220, 120].max() < 60  # débris en noir
    assert len(set(image[452, 100].tolist())) == 1  # la traînée n'est pas demandée : pixel resté gris
    assert image[0, 599].max() < couche.photos[1][0, 599]  # non annoté : assombri
    assert (couche.photos == avant).all()  # la photo d'origine n'est pas modifiée
    petite = affichage.reduire(image, cote=300)
    cadres = affichage.encadrer(petite, 600, couche.zones, choisie=0)
    assert petite.shape == cadres.shape == (300, 300, 3) and (petite != cadres).any()
    assert affichage.vue_zone(couche.photos[0], None, couche.zones[0], cote=200).shape == (200, 200, 3)


def test_meme_arrondi_partout():
    assert affichage.arrondir(396.45) == 396.5 and affichage.arrondir(76.5, 0) == 77
    zone = affichage.Zone(4, 396.45, True, (0, 10, 0, 10))
    assert affichage.decrire_zone(zone)["Surface (mm²)"] == 396.5


def test_page_affiche_les_indicateurs_et_les_zones(donnees):
    page = ouvrir()
    assert page.selectbox(key="couche").value == 13  # le score le plus haut d'abord
    assert page.metric[2].label == "Défauts signalés" and page.metric[2].value == "2"
    assert any("1 défaut sur 2" in m.value for m in page.markdown)
    page.toggle(key="annotation").set_value(False).run()
    assert not page.exception
    assert not any("Selon les experts" in e.value for e in [*page.markdown, *page.caption])


def test_decision_gardee_en_changeant_de_zone_et_de_couche(donnees):
    page = ouvrir()
    page.radio(key="decision_13_0").set_value("Défaut confirmé").run()
    next(b for b in page.button if b.label == "Zone suivante").click().run()
    assert page.selectbox(key="zone_13").value == 1
    page.radio(key="decision_13_1").set_value("Fausse alerte").run()
    page.selectbox(key="couche").set_value(4).run()
    assert any("ne signale aucun défaut" in i.value for i in page.info)
    page.selectbox(key="couche").set_value(13).run()
    assert not page.exception
    zones = next(d.value for d in page.dataframe if "Décision" in d.value)
    assert zones["Décision"].tolist() == ["Défaut confirmé", "Fausse alerte"]


def test_message_clair_sans_donnees(tmp_path, monkeypatch):
    monkeypatch.setenv("LPBF_DONNEES", str(tmp_path))
    page = ouvrir()
    assert "Aucune couche trouvée" in page.error[0].value
