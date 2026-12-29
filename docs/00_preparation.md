# Préparation

| Élément | Choix | Pourquoi |
|---|---|---|
| Données | Jamais sur GitHub, mode d'emploi dans `data/README.md` | Lourdes, et disponibles sur la page officielle |
| Modèles entraînés | Jamais sur GitHub | Fichiers lourds, qu'on peut recréer avec le code |
| Python | 3.13, versions fixées dans `requirements.txt` | Même résultat sur un autre ordinateur |
| Entraînement du réseau de neurones | Google Colab gratuit | Le PC n'a pas de carte graphique adaptée |
| Le reste des calculs | Sur le PC | Traitement d'images et méthodes simples, sans carte graphique |
| Tests | `pytest`, lancés par GitHub Actions à chaque envoi | Une erreur se voit tout de suite |

Le script `src/verifier_poste.py` contrôle le PC, les dossiers et les bibliothèques.

## Ce que dit la page officielle des données

[Page consultée](https://doi.org/10.13139/ORNLNCCS/1779073) le 29 décembre 2026 :

- trois technologies : fusion laser sur lit de poudre, fusion par faisceau d'électrons et projection de liant ;
- 20 couches par technologie, chacune avec une ou plusieurs images calibrées et une annotation pixel par pixel ;
- annotations faites par des experts, le plus souvent des techniciens machine ;
- 201 fichiers, environ 1,44 Go.

## Ce qu'elle ne dit pas

Réponses trouvées dans les fichiers : voir [Explorer les données](02_exploration.md).

- les formats des images et des annotations ;
- le nom des classes d'anomalies ;
- si les 20 couches se suivent et viennent de la même fabrication ;
- la licence, à lire avant de publier des extraits d'images.
