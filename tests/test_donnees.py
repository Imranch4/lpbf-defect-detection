"""Teste la lecture des couches et les mesures, sur de petites images fabriquées."""
import cv2
import numpy as np
import pytest

from donnees import CLASSES, DOSSIER_LASER, GROUPE_DE, GROUPES, lire_couche, lister_couches
from explorer import compter_pixels, hauteurs_trainees, inclusion, reduire_masque, tailles_taches


def fabriquer(dossier, numero, masque, taille_photo=None):
    taille = taille_photo or masque.shape
    for photo in "01":
        (dossier / "data" / "visible" / photo).mkdir(parents=True, exist_ok=True)
        image = np.full(taille, 100 + int(photo), np.uint8)
        cv2.imencode(".tif", image)[1].tofile(dossier / "data" / "visible" / photo / f"{numero:07d}.tif")
    (dossier / "annotations").mkdir(exist_ok=True)
    np.save(dossier / "annotations" / f"{numero:07d}.npy", masque)


@pytest.mark.parametrize("format_fichier", [np.int8, np.int32])
def test_lecture_unifie_les_formats(tmp_path, format_fichier):
    masque = np.zeros((20, 20), format_fichier)
    masque[0, 0], masque[1, 1] = -1, 8
    fabriquer(tmp_path, 7, masque)
    couche = lire_couche(7, tmp_path)
    assert lister_couches(tmp_path) == [7]
    assert couche.images.shape == (2, 20, 20) and couche.images[1, 0, 0] == 101
    assert couche.masque.dtype == np.int8 and couche.masque[0, 0] == -1 and couche.masque[1, 1] == 8


def test_refuse_des_tailles_differentes(tmp_path):
    fabriquer(tmp_path, 1, np.zeros((20, 20), np.int8), taille_photo=(20, 21))
    with pytest.raises(ValueError, match="tailles différentes"):
        lire_couche(1, tmp_path)


def test_refuse_une_classe_inconnue(tmp_path):
    fabriquer(tmp_path, 1, np.full((20, 20), 9, np.int8))
    with pytest.raises(ValueError, match="classe inconnue"):
        lire_couche(1, tmp_path)


def test_chaque_couche_est_dans_un_seul_groupe():
    couches = [c for groupe in GROUPES for c in groupe]
    assert len(couches) == len(set(couches)) == len(GROUPE_DE) == 20


@pytest.mark.skipif(not DOSSIER_LASER.exists(), reason="données non téléchargées")
def test_groupes_et_fichiers_correspondent():
    assert lister_couches() == sorted(GROUPE_DE)


def test_mesures():
    masque = np.zeros((300, 300), np.int8)
    masque[10:14, 20:280] = 3  # longue traînée de 4 px de haut
    masque[50:53, 50:53] = 3  # petite tache
    masque[0, 0] = -1
    comptes = compter_pixels(masque)
    assert len(comptes) == len(CLASSES) + 1 and comptes[0] == 1 and comptes[4] == 4 * 260 + 9
    assert sorted(tailles_taches(masque, 3)) == [9, 1040]
    assert list(hauteurs_trainees(masque)) == [4]


def test_inclusion():
    grand, petit = np.zeros((10, 10), bool), np.zeros((10, 10), bool)
    grand[:5], petit[:1] = True, True
    assert inclusion(grand, petit) == inclusion(petit, grand) == (1.0, 0.5)


def test_reduction_garde_les_trainees():
    masque = np.zeros((500, 500), np.int8)
    masque[250:254] = 3
    assert (reduire_masque(masque, 100) == 3).any()
