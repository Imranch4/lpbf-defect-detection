"""Teste l'évaluation finale sur des cas simples."""
import numpy as np
import pytest

from evaluer import f1_moyens, tirages_de_groupes
from mesures import NB_CLASSES, confusion, f1_moyen_defauts
from regles import juger


def test_f1_rapide_identique_a_la_mesure_principale():
    hasard = np.random.default_rng(0)
    tableaux = hasard.integers(0, 1000, (20, NB_CLASSES, NB_CLASSES))
    tableaux[0, 3] = 0  # une classe absente est ignorée
    assert f1_moyens(tableaux) == pytest.approx([f1_moyen_defauts(t) for t in tableaux])


def test_tirages_avec_remise_et_reproductibles():
    tirages = tirages_de_groupes(200)
    assert tirages.shape == (200, 14) and (tirages.sum(axis=1) == 14).all()
    assert tirages.max() > 1 and (tirages == tirages_de_groupes(200)).all()


def test_jugement_detaille():
    vrai, predit = np.zeros((400, 400), np.int8), np.zeros((400, 400), np.uint8)
    vrai[50:80, 50:80] = predit[50:55, 50:80] = 5  # 5 lignes sur 30 : trop peu
    vrai[200:230, 200:230] = 4
    predit[200:215, 200:230] = 3  # moitié signalée, mauvais nom
    j = juger(vrai, predit)
    assert dict(zip(j.reels.classes.tolist(), j.trouves.tolist())) == {5: False, 4: True}
    assert not j.bien_nommes.any() and not j.fausses.any()
    assert sorted(j.part_trouvee.tolist()) == pytest.approx([1 / 6, 1 / 2])


def test_otsu_compte_comme_une_seule_classe():
    vrai = np.array([[0, 4, 4, 0]], np.int8)
    tableau = confusion(vrai, np.array([[4, 4, 0, 0]], np.uint8))
    assert tableau[4, 4] == tableau[0, 4] == tableau[4, 0] == 1
