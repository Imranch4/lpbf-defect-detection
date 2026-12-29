"""Teste les mesures et les méthodes simples sur de petits exemples."""
import numpy as np
import pytest

from donnees import NON_ANNOTE
from mesures import confusion, f1_moyen_defauts, scores_defaut_ou_non, scores_par_classe
from methodes_simples import NOMS_INDICES, ReglageOtsu, decider, echantillon, indices, otsu


def test_scores_calcules_a_la_main():
    vrai = np.array([5, 5, 5, 5, 0, 0, NON_ANNOTE], np.int8)
    predit = np.array([5, 5, 5, 0, 5, 0, 5], np.uint8)
    s = scores_par_classe(confusion(vrai, predit))[5]
    assert s["precision"] == s["rappel"] == s["f1"] == 0.75 and s["iou"] == pytest.approx(3 / 5)


def test_classe_absente_ignoree_dans_la_moyenne():
    vrai = np.array([2, 2, 3, 3], np.int8)
    assert f1_moyen_defauts(confusion(vrai, np.array([2, 2, 0, 0]))) == 0.5  # 1 et 0 ; classes 4 et 5 absentes


def test_defaut_ou_non_ignore_le_nom():
    s = scores_defaut_ou_non(confusion(np.array([2, 5, 0, 6], np.int8), np.array([4, 4, 0, 0])))
    assert s["f1"] == 1


def test_otsu_trouve_une_zone_claire():
    photos = np.random.default_rng(0).normal(0, 0.1, (2, 200, 200)).astype(np.float32)
    photos[1, 50:80, 50:80] = 3
    masque = otsu(photos, ReglageOtsu(1, "clair", 0))
    assert masque[50:80, 50:80].all() and masque.sum() == 900


def test_indices_et_ligne_horizontale():
    photos = np.zeros((2, 256, 256), np.float32)
    photos[1, 100:103] = -1  # traînée sombre sur la photo après étalement
    tableau = indices(photos)
    assert tableau.shape == (256, 256, len(NOMS_INDICES))
    ligne = tableau[..., NOMS_INDICES.index("ligne horizontale (après étalement)")]
    assert ligne[101].max() < -0.8 and abs(ligne[200]).max() < 0.01


def test_echantillon_equilibre_et_sans_pixel_non_annote():
    masque = np.zeros((50, 50), np.int8)
    masque[0], masque[1, :5] = NON_ANNOTE, 5
    _, y = echantillon(np.zeros((50, 50, 1)), masque, 20, np.random.default_rng(0))
    assert (y == 0).sum() == 20 and (y == 5).sum() == 5 and (y >= 0).all()


def test_prudence_favorise_les_classes_frequentes():
    probas = np.array([[0.4, 0, 0, 0, 0, 0.6, 0]], np.float32)
    freq = np.array([0.8, 0.1, 0.02, 0.02, 0.02, 0.02, 0.02])
    assert decider(probas, freq, 0)[0] == 5 and decider(probas, freq, 1)[0] == 0
