# U-Net léger

Code : `src/unet.py` (réseau) et `src/entrainer_unet.py` (entraînement). Notebook : [entrainement_unet.ipynb](../notebooks/entrainement_unet.ipynb).

## Le réseau

Un U-Net est un réseau de neurones qui donne une classe à chaque pixel. Il **descend** : l'image rétrécit et le réseau voit de plus en plus large. Puis il **remonte** pour retrouver la taille d'origine. Des « ponts » recopient les détails de la descente vers la remontée ; sans eux, une traînée de 5 pixels de haut serait perdue.

Il est dit *léger* car il a environ 1,9 million de paramètres (les nombres ajustés pendant l'entraînement).

## Les choix

| Élément | Choix | Raison |
|---|---|---|
| Entrée | Les deux photos de la couche, en carrés de 512 pixels | Même information que la forêt, mais avec plus de contexte |
| Perte | Entropie croisée pondérée + Dice | La première juge chaque pixel et donne plus de poids aux classes rares ; la seconde juge la forme de chaque zone |
| Tirage des carrés | Deux sur trois visent un défaut ou de la suie | Au hasard pur, le réseau verrait surtout de la poudre |
| Augmentation | Retournements, contraste, luminosité, bruit | Créer des variantes réalistes à partir de peu de couches |
| Pas de rotation de 90° | | Les traînées sont toujours horizontales, et cette direction aide à les reconnaître |
| Durée | 3 000 itérations de 8 carrés par tour | Fixée à l'avance, identique pour les 5 tours |
| Hasard | Graine 42 | Refaire presque le même entraînement ; une carte graphique ne garantit pas un résultat identique au dernier chiffre |

## Le protocole

Il est le même que pour les méthodes simples :

1. Le réseau apprend sur 12 couches.
2. Toutes les 250 itérations, il est mesuré sur les 4 couches de réglage, et on garde la meilleure version.
3. La « prudence », qui tient compte de la rareté des classes, est choisie sur ces mêmes couches.
4. Les 4 couches de test sont prédites et enregistrées, **sans calculer leur score**.

## Refaire l'entraînement

1. `python src/preparer.py`, puis `python src/emballer_colab.py`.
2. Déposer `data/processed/lpbf_colab.zip` dans un dossier `lpbf` de Google Drive.
3. Ouvrir le notebook dans Google Colab, choisir un GPU et exécuter les cellules dans l'ordre.

Après une coupure, les tours déjà terminés sont conservés.
