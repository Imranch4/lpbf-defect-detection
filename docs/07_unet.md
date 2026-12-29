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

## L'entraînement

Les 5 tours ont pris 56 minutes au total sur la carte graphique gratuite de Google Colab (Tesla T4). Chiffres complets : [07_reglage_unet.json](resultats/07_reglage_unet.json).

![Progression de l'entraînement](../figures/07_courbes.png)

Chaque point est un contrôle rapide sur les couches de réglage. La progression est irrégulière, surtout au tour 5, car 4 couches de réglage font peu de cas à mesurer.

## Résultats sur les couches de réglage

**Ces scores ne sont pas le résultat final.** Ils viennent des couches qui ont servi à choisir la version gardée et la prudence. Ils sont donc optimistes, et davantage pour le U-Net que pour la forêt : la version du U-Net est choisie parmi 12, alors que la forêt n'a que sa prudence à régler. Seules les couches de test, encore jamais évaluées, permettront de conclure.

| | Random Forest | U-Net |
|---|---:|---:|
| **F1 moyen des 4 défauts** | 0,220 | **0,547** |
| Défaut ou non : précision | 0,513 | 0,794 |
| Défaut ou non : rappel | 0,376 | 0,736 |
| Défaut ou non : F1 | 0,434 | 0,764 |

| F1 par classe | Random Forest | U-Net | U-Net, précision | U-Net, rappel |
|---|---:|---:|---:|---:|
| Traînée du racleur | **0,180** | 0,133 | 0,182 | 0,104 |
| Étalement incomplet | 0,246 | **0,799** | 0,806 | 0,792 |
| Pièce qui dépasse | 0,330 | **0,793** | 0,887 | 0,717 |
| Débris | 0,123 | **0,462** | 0,470 | 0,454 |
| Suie | 0,649 | **0,741** | 0,691 | 0,799 |

| F1 moyen par tour | 1 | 2 | 3 | 4 | 5 |
|---|---:|---:|---:|---:|---:|
| Random Forest | 0,178 | 0,278 | 0,334 | 0,318 | 0,349 |
| U-Net | 0,562 | 0,350 | 0,488 | 0,515 | 0,455 |

![Random Forest et U-Net](../figures/07_unet.png)

## Ce qu'on observe

- **Voir plus large aide.** L'étalement incomplet passe de 0,246 à 0,799. La forêt le manquait parce qu'elle ne regarde qu'à quelques millimètres autour de chaque pixel.
- **Les traînées du racleur restent le point faible.** Le U-Net y fait moins bien que la forêt. Aux tours 2 et 3, il n'en trouve aucune sur les couches de réglage.
- **Une explication possible, non vérifiée** : aux tours 2 et 3, la version gardée est la plus précoce (itération 1 250). Le réseau n'avait peut-être pas encore appris ces lignes de quelques pixels de haut. La forêt, elle, reçoit un indice fait exprès pour les lignes horizontales.
- **D'autres erreurs se voient sur la figure** : le bas de la grande zone d'étalement incomplet est manqué (couche 15), et des pièces en treillis couvertes de suie sont prises pour des débris (couche 33).
- **Les scores changent beaucoup d'un tour à l'autre** (0,350 à 0,562). Avec 20 couches, un seul tour ne permettrait pas de conclure.

Le réseau n'a pas été réentraîné pour corriger les traînées : la durée et la règle de choix étaient fixées à l'avance.
