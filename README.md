# Chronic Disease Project

Projet académique : comparer des algorithmes d'Ensemble Learning pour prédire des maladies chroniques sur 16 datasets médicaux (cœur, foie, diabète, reins, peau).

Article de référence : Mahajan et al. (2024), *A comparative evaluation of machine learning ensemble approaches for disease prediction using multiple datasets*, Health and Technology.

Méthode : **TDSP** (Team Data Science Process).

## Version V0 : nettoyage et préparation des données

| Dossier | Contenu |
|---|---|
| `src/` | Code du pipeline : acquisition, compréhension, nettoyage, préparation, vérifications |
| `notebooks/` | Notebook d'inventaire des données |
| `reports/` | Rapports de compréhension, de nettoyage et d'audit |
| `output/pdf/` | Rapport du pipeline TDSP et audit des datasets |

Les données ne sont **pas** dans ce dépôt. Elles viennent de Kaggle et de l'UCI, et doivent être placées dans `data/`.

## Installation

```
python -m pip install -r requirements.txt
```

## Prochaines versions

- Modélisation : 6 algorithmes d'Ensemble Learning et suivi avec MLflow
- Évaluation et comparaison avec l'article
- Déploiement
