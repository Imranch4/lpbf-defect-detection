"""Teste le U-Net, sa perte et le tirage des carrés. Ignoré si PyTorch n'est pas installé."""
import numpy as np
import pytest

torch = pytest.importorskip("torch")

from donnees import NON_ANNOTE  # noqa: E402
from entrainer_unet import predire  # noqa: E402
from unet import Reservoir, UNet, charger, perte, poids_classes  # noqa: E402

PROCESSEUR = torch.device("cpu")


def test_forme_de_sortie_et_modele_leger():
    modele = UNet()
    assert modele(torch.zeros(1, 2, 64, 96)).shape == (1, 7, 64, 96)
    assert sum(p.numel() for p in modele.parameters()) < 2_500_000


def test_perte_faible_si_juste_forte_si_faux():
    masque = torch.randint(0, 7, (1, 32, 32), generator=torch.Generator().manual_seed(0))
    juste = torch.nn.functional.one_hot(masque, 7).permute(0, 3, 1, 2) * 20.0
    assert perte(juste, masque, torch.ones(7)) < 0.01 < 1 < perte(-juste, masque, torch.ones(7))


def test_pixels_non_annotes_sans_effet():
    masque = torch.zeros(1, 32, 32, dtype=torch.long)
    masque[:, 16:] = NON_ANNOTE
    a = torch.randn(1, 7, 32, 32, generator=torch.Generator().manual_seed(0))
    b = a.clone()
    b[:, :, 16:] = 99  # seule la zone non annotée change
    assert torch.isclose(perte(a, masque, torch.ones(7)), perte(b, masque, torch.ones(7)))


def test_classe_rare_pese_plus():
    poids = poids_classes(np.array([0.8, 0.1, 0.01, 0.02, 0.02, 0.01, 0.04]))
    assert poids[2] > poids[1] > poids[0] and poids.mean() == pytest.approx(1)


def test_reservoir_vise_les_defauts_et_reste_reproductible():
    photos, masque = np.zeros((2, 400, 400), np.float32), np.zeros((400, 400), np.int8)
    masque[10:14, 10:14] = 5  # un seul petit débris
    lots = [Reservoir([(photos, masque)], PROCESSEUR, 1, cote=64).lot(30) for _ in range(2)]
    assert torch.equal(lots[0][0], lots[1][0]) and torch.equal(lots[0][1], lots[1][1])
    assert (lots[0][1] == 5).flatten(1).any(1).float().mean() > 0.4  # au hasard pur : moins de 10 %


def test_le_modele_apprend_un_exemple_simple():
    torch.manual_seed(0)
    photo = torch.randn(1, 2, 64, 64) * 0.1
    photo[:, 1, 20:40, 20:40] += 3
    masque = torch.zeros(1, 64, 64, dtype=torch.long)
    masque[:, 20:40, 20:40] = 4
    modele = UNet(base=4, niveaux=3)
    optimiseur = torch.optim.AdamW(modele.parameters(), lr=1e-2)
    for _ in range(40):
        optimiseur.zero_grad()
        perte(modele(photo), masque, torch.ones(7)).backward()
        optimiseur.step()
    modele.eval()
    assert (modele(photo).argmax(1) == masque).float().mean() > 0.98


def test_prediction_couvre_toute_l_image():
    probas = predire(UNet(base=2, niveaux=3), np.zeros((2, 600, 530), np.float32), PROCESSEUR)
    assert probas.shape == (7, 600, 530) and np.allclose(probas.sum(0), 1, atol=1e-4)


def test_modele_enregistre_puis_relu(tmp_path):
    modele, x = UNet().eval(), torch.randn(1, 2, 32, 32)
    torch.save({"poids": modele.state_dict(), "frequences": torch.full((7,), 1 / 7), "prudence": 0.25}, tmp_path / "m.pt")
    relu, frequences, prudence = charger(tmp_path / "m.pt")
    assert torch.equal(modele(x), relu(x)) and frequences.sum() == pytest.approx(1) and prudence == 0.25
