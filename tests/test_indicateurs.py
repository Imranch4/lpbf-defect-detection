"""Teste les indicateurs par couche sur des cas calculés à la main."""
import numpy as np
import pytest

from donnees import NON_ANNOTE
from indicateurs import Poids, Zone, accord_des_rangs, indicateurs, lister_zones, points, score_risque


def masque_exemple():
    masque = np.zeros((600, 600), np.int8)
    masque[100:200, 100:200] = 1  # une pièce
    masque[205:225, 100:120] = 5  # débris de 400 px (4 mm²), à moins de 2 mm de la pièce
    masque[400:440, 400:450] = 5  # débris de 2 000 px (20 mm²), loin de tout
    masque[550:555, 0:300] = 2  # traînée de 1 500 px (15 mm²), loin de tout
    return masque


def test_zones_classees_et_situees():
    zones = lister_zones(masque_exemple())
    assert [(z.classe, z.surface_mm2, z.pres_d_une_piece) for z in zones] == [(5, 20.0, False), (5, 4.0, True), (2, 15.0, False)]
    assert [points(z) for z in zones] == [2 * 2, 2 * 1 * 2, 1 * 2]
    assert zones[1].cadre == (205, 225, 100, 120)


def test_score_entre_0_et_100():
    grave = Zone(4, 500.0, True, (0, 1, 0, 1))
    assert points(grave) == 18  # le maximum
    assert score_risque([]) == 0
    assert score_risque([grave] * 10) == pytest.approx(100 * 180 / 280)
    assert score_risque([grave] * 10_000) < 100


def test_les_poids_changent_le_score():
    zone = Zone(2, 5.0, True, (0, 1, 0, 1))
    assert points(zone) == 2 and points(zone, Poids(pres_d_une_piece=1)) == 1


def test_surface_calculee_sur_la_zone_annotee():
    masque = masque_exemple()
    masque[:, 500:] = NON_ANNOTE
    bilan = indicateurs(masque)
    assert bilan["surface_anormale_%"] == pytest.approx(100 * 3900 / (600 * 500), abs=1e-3)
    assert bilan["nombre_defauts"] == 3 and bilan["plus_grand_mm2"] == 20.0 and bilan["defauts_pres_d_une_piece"] == 1


def test_couche_sans_defaut():
    bilan = indicateurs(np.zeros((300, 300), np.int8))
    assert bilan["score_risque"] == bilan["nombre_defauts"] == bilan["plus_grand_mm2"] == 0


def test_accord_des_rangs():
    a = np.array([1.0, 2, 3, 4])
    assert accord_des_rangs(a, a**3) == pytest.approx(1) and accord_des_rangs(a, -a) == pytest.approx(-1)
    # Ex æquo : même valeur que la formule de Spearman avec rangs moyens.
    assert accord_des_rangs(np.array([1.0, 2, 2, 3]), a) == pytest.approx(0.9486833)
