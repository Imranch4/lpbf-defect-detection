"""Vérifie qu'aucune couche de test ne peut servir à l'entraînement ou aux réglages."""
import numpy as np

from donnees import GROUPE_DE, GROUPES
from repartir import COUCHES_PAR_PARTIE, defauts_par_groupe, desequilibre, repartitions
from validation import PARTIES, tours


def test_repartition_figee():
    """Si ce test échoue, les résultats ne sont plus comparables aux précédents."""
    assert PARTIES == ((4, 15, 16, 18), (6, 20, 21, 22), (7, 8, 17, 33), (10, 11, 12, 13), (14, 19, 161, 216))


def test_chaque_couche_testee_une_seule_fois():
    testees = [n for tour in tours() for n in tour.tester]
    assert sorted(testees) == sorted(GROUPE_DE)
    assert all(len(p) == COUCHES_PAR_PARTIE for p in PARTIES)


def test_aucune_fuite_entre_les_trois_roles():
    for tour in tours():
        roles = [{GROUPE_DE[n] for n in couches} for couches in (tour.apprendre, tour.regler, tour.tester)]
        assert not (roles[0] & roles[1] or roles[0] & roles[2] or roles[1] & roles[2])
        assert len(tour.apprendre) + len(tour.regler) + len(tour.tester) == 20


def test_chaque_partie_contient_les_quatre_defauts():
    defauts = defauts_par_groupe()
    for partie in PARTIES:
        assert (defauts[[g[0] in partie for g in GROUPES]].sum(axis=0) > 0).all()


def test_recherche_complete_sur_un_petit_cas():
    # Groupes de 2, 2, 1 et 3 couches : une seule façon de faire deux parties de 4.
    assert list(repartitions((0, 1, 2, 3), [2, 2, 1, 3])) == [((0, 1), (2, 3))]


def test_desequilibre_nul_si_parfait():
    assert desequilibre(np.full((5, 4), 7)) == 0
