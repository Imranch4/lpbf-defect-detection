# Validation croisée

Code : `src/validation.py` (répartition figée) et `src/repartir.py` (recherche).

![Les cinq tours](../figures/05_validation.png)

## Le principe

Avec 20 couches, en réserver quelques-unes pour un test unique donnerait un résultat trop dépendant du choix. On fait donc **5 tours**. À chaque tour :

- **3 parties pour apprendre** : le modèle s'entraîne dessus ;
- **1 partie pour régler** : elle sert à choisir quand arrêter l'entraînement et à fixer les seuils ;
- **1 partie pour tester** : le modèle ne l'a jamais vue.

Après les 5 tours, chaque couche a été testée une fois.

## Les règles de répartition

1. Les couches qui montrent les mêmes pièces restent ensemble : on répartit les 14 groupes, pas les 20 couches.
2. Chaque partie a 4 couches et contient les 4 types de défaut.
3. Parmi les répartitions possibles, on garde la plus équilibrée en nombre de défauts.

Le programme a essayé les **46 305 répartitions** de 4 couches par partie. Seules 6 960 mettent les 4 types de défaut dans chaque partie.

| Partie | Couches | Traînée du racleur | Étalement incomplet | Pièce qui dépasse | Débris |
|---:|---|---:|---:|---:|---:|
| 1 | 4, 15, 16, 18 | 6 | 3 | 12 | 16 |
| 2 | 6, 20, 21, 22 | 35 | 1 | 99 | 8 |
| 3 | 7, 8, 17, 33 | 29 | 2 | 16 | 9 |
| 4 | 10, 11, 12, 13 | 13 | 3 | 86 | 105 |
| 5 | 14, 19, 161, 216 | 9 | 4 | 12 | 57 |

## Ce qu'il faut garder en tête

- **La répartition reste inégale.** Les groupes les plus chargés ne peuvent pas être coupés.
- **Certains tours seront difficiles.** Aux tours 1 et 2, le modèle apprend sans la partie 2, donc sans le groupe qui contient 83,1 % des pixels « pièce qui dépasse ». Aux tours 3 et 4, il apprend sans la partie 4, donc sans celui qui contient 64,7 % des pixels de débris.
- **L'étalement incomplet repose sur peu de cas** : de 1 à 4 défauts par partie.
- **Les annotations ont servi à équilibrer les parties**, pas à régler un modèle.
- Deux groupes différents pourraient venir d'une même fabrication : le jeu de données ne le dit pas.

Des tests vérifient à chaque envoi qu'aucun groupe ne se trouve dans deux rôles à la fois.
