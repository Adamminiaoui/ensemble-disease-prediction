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

Les données ne sont **pas** dans ce dépôt. Elles viennent de Kaggle et de l'UCI, et doivent être placées dans `data/` (voir le tableau « Données »).

## Installation

```
python -m pip install -r requirements.txt
```

## Avancement par rapport à la V0

| Étape | V0 | Maintenant |
|---|---|---|
| **Imputation (nombres)** | `SimpleImputer` : médiane | Moyenne de deux prédictions : Random Forest (100 arbres) et `KNNImputer` (k = 5) |
| **Imputation (catégories)** | `SimpleImputer` : valeur la plus fréquente | `RandomForestClassifier` (100 arbres) |
| **Évaluation de l'imputation** | Aucune | 10 % des valeurs connues du Train sont masquées puis prédites : MAE, RMSE et accuracy |
| **D08** | 269 doublons gardés, split par groupe (`StratifiedGroupKFold`) | Doublons supprimés : 520 → 251 lignes |
| **D15** | 10 015 images, split par groupe (`lesion_id`) | Une image par `lesion_id` : 7 470 lignes ; `dx_type` retirée (risque de fuite de données) |
| **Valeurs impossibles** | D01, D03, D09 | Ajout de `ST slope = 0` (D01) et `age = 0` (D15), traitées comme manquantes |
| **Configuration** | Règles écrites dans le code Python | `config/datasets.json` : cible, types, colonnes retirées et codes manquants des 16 datasets |

L'imputation est apprise sur le **Train** seulement, puis appliquée au Test, pour éviter la fuite de données. Le split est maintenant le même pour les 16 datasets : 80 % / 20 %, stratifié, avec `random_state = 42` (dans la V0, D08, D10 et D15 avaient un split par groupe).

Le travail se trouve dans `notebooks/EnsembleLearning.ipynb`. Les résultats de la préparation sont dans `reports/preparation_report.csv` et `reports/imputation_evaluation.csv`. Le script qui les produit, `pipeline.py`, sera ajouté avec la modélisation : sans lui, les dernières cellules du notebook (valeurs manquantes) ne peuvent pas être relancées.

## Données

| ID | Fichier attendu (à renommer si besoin) | Source |
|---|---|---|
| D01 | `data/original/D01/heart_statlog_cleveland_hungary_final.csv` | Kaggle, *Heart Disease Dataset (Comprehensive)* |
| D02 | `data/original/D02/D02_heart_attack.csv` | https://doi.org/10.24432/C52P4X |
| D03 | `data/original/D03/heart.csv` | https://www.kaggle.com/datasets/johnsmith88/heart-disease-dataset |
| D04 | `data/original/D04/heart_failure_clinical_records.csv` | UCI, *Heart Failure Clinical Records* (Chicco & Jurman, 2020) |
| D05 | `data/original/D05/liver_disorders_complet.csv` | https://archive.ics.uci.edu/ml/datasets/Liver+Disorders |
| D06 | `data/original/D06/D06_indian_liver.csv` | https://archive.ics.uci.edu/ml/datasets/ILPD+%28Indian+Liver+Patient+Dataset%29 |
| D07 | `data/original/D07/covid-liver.csv` | https://www.kaggle.com/datasets/fedesoriano/covid19-effect-on-liver-cancer-prediction-dataset |
| D08 | `data/original/D08/D08_early_diabetes.csv` | https://archive.ics.uci.edu/dataset/529/early+stage+diabetes+risk+prediction+dataset |
| D09 | `data/original/D09/diabetes.csv` | https://www.kaggle.com/abdallamahgoub/diabetes |
| D10 | `data/original/D10/diabetes_dataset__2019.csv` | https://www.kaggle.com/datasets/tigganeha4/diabetes-dataset-2019 |
| D11 | `data/original/D11/messidor_features.arff` | UCI, *Diabetic Retinopathy Debrecen* (Antal & Hajdu, 2014) |
| D12 | `data/original/D12/kidney_disease.csv` | https://www.kaggle.com/datasets/mansoordaku/ckdisease |
| D13 | `data/original/D13/new_model.csv` | https://www.kaggle.com/datasets/abhia1999/chronic-kidney-disease |
| D14 | `data/original/D14/kidney-stone-dataset.csv` | https://www.kaggle.com/datasets/harshghadiya/kidneystone |
| D15 | `data/original/D15/HAM10000_metadata.csv` | https://www.kaggle.com/datasets/kmader/skin-cancer-mnist-ham10000 |
| D16 | `data/original/D16/D16_dermatology.csv` | https://archive.ics.uci.edu/ml/datasets/Dermatology |

## Prochaines étapes

- Modélisation : `pipeline.py`, 6 algorithmes d'Ensemble Learning et suivi avec MLflow
- Évaluation et comparaison avec l'article
- Rapport final et site web
