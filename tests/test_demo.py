"""Vérifie les 5 vraies couches fournies avec la démonstration en ligne."""
import json

import pytest
from streamlit.testing.v1 import AppTest

import affichage
from indicateurs import RESULTATS
from preparer_demo import COUCHES_DEMO, DEMO


@pytest.fixture
def demo(monkeypatch):
    monkeypatch.setenv("LPBF_DONNEES", str(DEMO))


def test_la_demo_sert_seulement_sans_les_donnees_completes(tmp_path, monkeypatch):
    monkeypatch.delenv("LPBF_DONNEES", raising=False)
    monkeypatch.setattr(affichage, "RACINE", tmp_path)
    assert affichage.dossier_donnees() == DEMO
    predictions = tmp_path / "data" / "processed" / "predictions" / "unet"
    predictions.mkdir(parents=True)
    (predictions / "0004.npz").touch()
    assert affichage.dossier_donnees() == tmp_path / "data" / "processed"


@pytest.mark.parametrize("numero", COUCHES_DEMO)
def test_memes_chiffres_que_le_rapport(demo, numero):
    publies = json.loads(RESULTATS.read_text(encoding="utf-8"))["par_couche"][str(numero)]
    couche = affichage.charger_couche(numero)
    for bilan, publie in ((couche.bilan_unet, publies["U-Net"]), (couche.bilan_annotation, publies["Annotation"])):
        for cle, valeur in publie.items():
            assert bilan[cle] == pytest.approx(valeur, abs=0.01), cle


def test_page_de_demonstration(demo):
    assert affichage.couches_disponibles() == sorted(COUCHES_DEMO)
    page = AppTest.from_file(affichage.__file__.replace("affichage.py", "tableau_de_bord.py"), default_timeout=90).run()
    assert not page.exception
    assert any("5 couches sur 20" in c.value for c in page.caption)
    classement = next(d.value for d in page.dataframe if "Score du U-Net" in d.value)
    assert len(classement) == 20  # les scores de toutes les couches restent visibles
