"""Teste la normalisation, le découpage et le recollage."""
import numpy as np
import pytest

from preparer import Recolleur, coins, extraire, gris_poudre, normaliser, positions, verifier_poudre


def photo_test(poudre: int, piece: int = 220, bruit: float = 2) -> np.ndarray:
    hasard = np.random.default_rng(0)
    photo = np.clip(hasard.normal(poudre, bruit, (300, 300)), 0, 255).astype(np.uint8)
    # 40 % de métal : clair et granuleux, comme sur les vraies photos
    photo[:120] = np.clip(hasard.normal(piece, piece / 6, (120, 300)), 0, 255)
    photo[0, 0] = piece
    return photo


def test_gris_poudre_resiste_aux_grandes_pieces():
    photo = photo_test(90, bruit=5)
    assert abs(gris_poudre(photo) - 90) <= 1 and np.median(photo) >= 93


def test_refuse_deux_photos_incoherentes():
    assert verifier_poudre(np.stack([photo_test(88), photo_test(95)]), 1)
    with pytest.raises(ValueError, match="incohérent"):
        verifier_poudre(np.stack([photo_test(60), photo_test(95)]), 1)


def test_normaliser_met_la_poudre_a_zero_quel_que_soit_l_eclairage():
    sombre, claire = normaliser(np.stack([photo_test(80, 160), photo_test(100, 200)]))
    assert abs(np.median(sombre[150:])) < 0.2 and abs(np.median(claire[150:])) < 0.2
    assert sombre[0, 0] == pytest.approx(claire[0, 0], abs=0.15)  # même pièce, même valeur


def test_normaliser_garde_l_ordre_des_gris():
    degrade = np.full((256, 300), 90, np.uint8)
    degrade[:, 0] = np.arange(256)
    assert (np.diff(normaliser(degrade[None])[0, :, 0]) > 0).all()


@pytest.mark.parametrize("longueur, nombre", [(2325, 9), (2174, 8), (512, 1)])
def test_positions_couvrent_tout(longueur, nombre):
    p = positions(longueur)
    assert len(p) == nombre and p[0] == 0 and p[-1] == longueur - 512
    assert all(0 < b - a <= 256 for a, b in zip(p, p[1:]))


def test_image_trop_petite():
    with pytest.raises(ValueError, match="trop petite"):
        positions(500)


def test_decouper_puis_recoller_redonne_l_image():
    image = np.random.default_rng(1).normal(size=(3, 90, 75)).astype(np.float32)
    recolleur = Recolleur(3, 90, 75, cote=32)
    for coin in coins(90, 75, cote=32, pas=16):
        recolleur.ajouter(extraire(image, coin, 32), coin)
    assert np.allclose(recolleur.resultat(), image, atol=1e-5)


def test_recolleur_signale_un_trou():
    recolleur = Recolleur(1, 64, 64, cote=32)
    recolleur.ajouter(np.ones((1, 32, 32)), (0, 0))
    with pytest.raises(ValueError, match="aucun carré"):
        recolleur.resultat()
