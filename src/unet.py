"""Le U-Net léger, sa fonction de perte et le tirage des carrés d'entraînement."""
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from donnees import NON_ANNOTE
from mesures import NB_CLASSES
from preparer import COTE
from regles import CLASSES_MODELE, DEFAUTS

SUIE = len(CLASSES_MODELE) - 1


def double_convolution(entree: int, sortie: int) -> nn.Sequential:
    """Deux filtres 3 x 3 à la suite : la brique de base du réseau."""
    return nn.Sequential(
        nn.Conv2d(entree, sortie, 3, padding=1, bias=False), nn.BatchNorm2d(sortie), nn.ReLU(inplace=True),
        nn.Conv2d(sortie, sortie, 3, padding=1, bias=False), nn.BatchNorm2d(sortie), nn.ReLU(inplace=True),
    )


class UNet(nn.Module):
    """Descend pour voir large, remonte pour redevenir précis.

    Les « ponts » recopient les détails de la descente vers la remontée : sans eux,
    une traînée de 5 pixels de haut serait perdue.
    """

    def __init__(self, entrees: int = 2, classes: int = NB_CLASSES, base: int = 16, niveaux: int = 5):
        super().__init__()
        largeurs = [base * 2**i for i in range(niveaux)]
        self.descente = nn.ModuleList(double_convolution(a, b) for a, b in zip([entrees, *largeurs], largeurs))
        inverse = largeurs[::-1]
        self.agrandir = nn.ModuleList(nn.ConvTranspose2d(a, b, 2, stride=2) for a, b in zip(inverse, inverse[1:]))
        self.remontee = nn.ModuleList(double_convolution(2 * b, b) for b in inverse[1:])
        self.sortie = nn.Conv2d(base, classes, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        ponts = []
        for i, bloc in enumerate(self.descente):
            x = bloc(x if i == 0 else F.max_pool2d(x, 2))
            ponts.append(x)
        for agrandir, bloc, pont in zip(self.agrandir, self.remontee, ponts[-2::-1]):
            x = bloc(torch.cat([agrandir(x), pont], dim=1))
        return self.sortie(x)


def poids_classes(frequences: np.ndarray) -> torch.Tensor:
    """Une classe rare pèse plus lourd. La racine carrée évite les excès."""
    poids = 1 / np.sqrt(np.maximum(frequences, 1e-4))
    return torch.tensor(poids / poids.mean(), dtype=torch.float32)


def perte(sorties: torch.Tensor, masques: torch.Tensor, poids: torch.Tensor) -> torch.Tensor:
    """Entropie croisée pondérée (chaque pixel) + Dice (la forme de chaque classe).

    Les pixels non annotés (-1) ne comptent ni dans l'une ni dans l'autre.
    """
    sorties = sorties.float()
    entropie = F.cross_entropy(sorties, masques, weight=poids, ignore_index=NON_ANNOTE)
    annotes = (masques != NON_ANNOTE).unsqueeze(1)
    vrais = F.one_hot(masques.clamp(min=0), sorties.shape[1]).permute(0, 3, 1, 2) * annotes
    probas = sorties.softmax(dim=1) * annotes
    commun, total = (probas * vrais).sum((0, 2, 3)), (probas + vrais).sum((0, 2, 3))
    presentes = vrais.sum((0, 2, 3)) > 0
    dice = 1 - (2 * commun[presentes] + 1) / (total[presentes] + 1)
    return entropie + dice.mean()


class Reservoir:
    """Garde les couches d'apprentissage en mémoire et y tire des carrés au hasard."""

    CENTRES = (*DEFAUTS, SUIE)

    def __init__(self, couches: list[tuple[np.ndarray, np.ndarray]], appareil: torch.device, graine: int, cote: int = COTE):
        self.hasard = np.random.default_rng(graine)
        self.cote = cote
        self.photos = [torch.from_numpy(p).to(appareil) for p, _ in couches]
        self.masques = [torch.from_numpy(m.astype(np.int64)).to(appareil) for _, m in couches]
        self.generateur = torch.Generator(appareil).manual_seed(graine)
        # Quelques milliers de positions par classe et par couche suffisent pour bien viser.
        self.positions = {c: {} for c in self.CENTRES}
        for i, (_, m) in enumerate(couches):
            for c in self.CENTRES:
                ici = np.flatnonzero(m == c)
                if len(ici):
                    ici = self.hasard.choice(ici, min(20_000, len(ici)), replace=False)
                    self.positions[c][i] = np.stack(np.unravel_index(ici, m.shape), axis=1)

    def _coin(self) -> tuple[int, int, int]:
        """Deux carrés sur trois visent un défaut ou de la suie, le reste est pris n'importe où."""
        if self.hasard.random() < 2 / 3:
            presentes = [c for c in self.CENTRES if self.positions[c]]
            par_couche = self.positions[presentes[self.hasard.integers(len(presentes))]]
            i = list(par_couche)[self.hasard.integers(len(par_couche))]  # chaque couche a la même chance
            y, x = par_couche[i][self.hasard.integers(len(par_couche[i]))] - self.hasard.integers(self.cote, size=2)
        else:
            i = int(self.hasard.integers(len(self.photos)))
            y, x = (self.hasard.integers(t) for t in self.masques[i].shape)
        haut, large = self.masques[i].shape
        return i, int(np.clip(y, 0, haut - self.cote)), int(np.clip(x, 0, large - self.cote))

    def lot(self, taille: int) -> tuple[torch.Tensor, torch.Tensor]:
        photos, masques = [], []
        for _ in range(taille):
            i, y, x = self._coin()
            photo = self.photos[i][:, y : y + self.cote, x : x + self.cote]
            masque = self.masques[i][y : y + self.cote, x : x + self.cote]
            # Augmentation : retournements seulement. Pas de rotation de 90° : les traînées
            # sont toujours horizontales, et cette direction aide à les reconnaître.
            axes = [a for a in (-2, -1) if self.hasard.random() < 0.5]
            photos.append(photo.flip(axes) if axes else photo)
            masques.append(masque.flip(axes) if axes else masque)
        x = torch.stack(photos)
        # Augmentation : contraste, luminosité et bruit, tirés pour chaque carré.
        alea = torch.rand(2, taille, 1, 1, 1, device=x.device, generator=self.generateur) * 2 - 1
        bruit = torch.randn(x.shape, device=x.device, generator=self.generateur)
        return x * (1 + 0.15 * alea[0]) + 0.15 * alea[1] + 0.05 * bruit, torch.stack(masques)


def charger(chemin: Path) -> tuple[UNet, np.ndarray, float]:
    """Relit un modèle entraîné : (réseau, fréquence de chaque classe, prudence)."""
    # weights_only : lit seulement des nombres, jamais du code caché dans le fichier.
    contenu = torch.load(chemin, map_location="cpu", weights_only=True)
    modele = UNet()
    modele.load_state_dict(contenu["poids"])
    return modele.eval(), contenu["frequences"].numpy(), contenu["prudence"]
