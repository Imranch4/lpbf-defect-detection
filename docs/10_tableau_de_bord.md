# Tableau de bord

Il aide un ingénieur à choisir la couche à regarder d'abord, puis les zones à vérifier dessus. **L'outil propose, l'humain décide.**

![Tableau de bord](../figures/10_tableau_de_bord.png)

## L'ouvrir

```powershell
.venv\Scripts\python -m streamlit run src\tableau_de_bord.py
```

La page s'ouvre dans le navigateur. Pour l'arrêter : `Ctrl + C` dans le terminal.

Il faut avant tout avoir préparé les images (`python src/preparer.py`) et rangé les prédictions du U-Net dans `data/processed/predictions/unet/` (voir [07_unet.md](07_unet.md)). Sans elles, la page l'indique au lieu de s'afficher vide.

## Ce qu'on y trouve

| Partie | Contenu |
|---|---|
| Une couche | Les indicateurs, la photo, l'annotation des experts et la prédiction du U-Net côte à côte |
| Zones à vérifier | Les zones triées par priorité, en gros plan, avec une décision et une remarque à saisir |
| Toutes les couches | Le classement par score de risque |
| Aide et limites | Ce que le U-Net fait mal, avec les chiffres mesurés |

- **Priorité d'une zone** : ses points, soit gravité × taille × position ([définition](09_indicateurs.md)).
- **Décision** : à vérifier, défaut confirmé, fausse alerte ou « je ne sais pas ». Le tableau se télécharge en CSV, un format qui s'ouvre dans Excel.
- **Comparer à l'annotation des experts** : en fabrication, cette annotation n'existe pas. Le bouton permet de la masquer, pour voir l'outil comme un ingénieur le verrait.

## Choix

- **Prédictions de test seulement.** Chaque couche affichée a été prédite par un modèle qui ne l'a jamais vue.
- **Calcul fait à l'avance.** La page relit les prédictions enregistrées ; elle ne lance pas le réseau, qui demande environ 50 secondes par couche.
- **Aucune évolution dans le temps**, car les couches ne se suivent pas.
- **Les faiblesses sont affichées.** Une phrase rappelle sur chaque couche qu'un score bas ne veut pas dire que la couche est saine.

## Vérifications

- Les indicateurs, les défauts trouvés et les fausses alertes affichés sont identiques à ceux des étapes précédentes, pour les 20 couches.
- Des tests automatiques ouvrent la page avec des couches inventées. Ils vérifient l'affichage, la conservation des décisions et le message en l'absence de données.

## Limites

- Les décisions ne sont pas enregistrées sur le disque : il faut télécharger le tableau avant de fermer la page.
- La page fonctionne en local. Elle n'est pas en ligne, car les conditions de réutilisation des images ne sont pas précisées dans le jeu de données.
