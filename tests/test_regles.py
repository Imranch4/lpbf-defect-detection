"""Teste les règles du cahier des charges sur des cas simples dont on connaît la réponse."""
import numpy as np
import pytest

import regles
from donnees import NON_ANNOTE
from regles import Bilan, comparer, regrouper, trouver_defauts


def vide(cote=400):
    return np.zeros((cote, cote), np.int8)


def test_valeurs_fixees():
    """Si ce test échoue, une règle a changé : l'expliquer dans « Modifications »."""
    assert (regles.ECART_MAX_PX, regles.SURFACE_MIN_PX, regles.TOLERANCE_PX) == (20, 100, 5)
    assert (regles.PART_TROUVEE_MIN, regles.PART_JUSTE_MIN, regles.GRAINE) == (0.20, 0.20, 42)
    assert regles.DEFAUTS == (2, 3, 4, 5) and len(regles.CLASSES_MODELE) == 7


def test_regroupement():
    origine = np.array([[-1, 0, 1, 3], [4, 5, 6, 7], [8, 0, 0, 0]], np.int8)
    assert regrouper(origine).tolist() == [[-1, 0, 1, 2], [3, 4, 5, 4], [6, 0, 0, 0]]


def test_saut_du_racleur_refuse():
    with pytest.raises(ValueError, match="non prévues"):
        regrouper(np.full((3, 3), 2, np.int8))


def test_taches_proches_reunies_et_petites_ignorees():
    masque = vide()
    masque[50:60, 50:60] = masque[50:60, 75:85] = 5  # 15 px d'écart : un seul défaut
    masque[50:60, 200:210] = 5  # loin : un autre défaut
    masque[300:305, 300:305] = 5  # 25 px : trop petit
    masque[50:60, 62:73] = 6  # la suie n'est pas un défaut
    defauts = trouver_defauts(masque)
    assert sorted(defauts.surfaces.tolist()) == [100, 200] and set(defauts.classes) == {5}


def test_prediction_parfaite():
    vrai = vide()
    vrai[50:80, 50:80], vrai[200:205, 100:300] = 5, 2
    assert comparer(vrai, vrai) == Bilan(2, 2, 2, 2, 0, 0.0)


def test_mauvaise_classe_et_fausse_alerte():
    vrai, predit = vide(), vide()
    vrai[50:80, 50:80] = predit[50:80, 50:80] = 5
    predit[50:80, 50:80] = 4  # bon endroit, mauvais nom
    predit[300:320, 300:320] = 5  # rien à cet endroit
    bilan = comparer(vrai, predit)
    assert (bilan.trouves, bilan.bien_nommes, bilan.alertes, bilan.fausses_alertes) == (1, 0, 2, 1)
    assert bilan.surface_fausse_alerte == pytest.approx(400 / 400**2)


def test_zone_non_annotee_ignoree():
    vrai, predit = vide(), vide()
    vrai[200:] = NON_ANNOTE
    predit[300:320, 300:320] = 5
    assert comparer(vrai, predit) == Bilan(0, 0, 0, 0, 0, 0.0)


def test_tout_signaler_se_voit_dans_la_surface():
    """Tout signaler trouve tout avec une seule fausse alerte : la surface révèle la triche."""
    vrai, predit = vide(), np.full((400, 400), 5, np.int8)
    vrai[50:80, 50:80] = 5
    bilan = comparer(vrai, predit)
    assert (bilan.trouves, bilan.fausses_alertes) == (1, 1) and bilan.surface_fausse_alerte > 0.98
