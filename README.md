# Prédiction de maladies par apprentissage d'ensemble

Projet académique du groupe **Deep Thinkers**. Nous comparons six algorithmes d'ensemble (Bagging, Random Forest, AdaBoost, Gradient Boosting, XGBoost et Stacking) sur 16 jeux de données médicaux : cœur, foie, diabète, reins et peau. Cinq modèles sont ensuite réunis dans un site web, **EarlySign** : **[deep-thinkers.onrender.com](https://deep-thinkers.onrender.com)** (environ une minute d'attente s'il est en veille).

Article de référence : Mahajan et al. (2024), [*A comparative evaluation of machine learning ensemble approaches for disease prediction using multiple datasets*](https://doi.org/10.1007/s12553-024-00835-w). Méthode : TDSP (Team Data Science Process).

> Ce projet est académique. Le site ne pose pas de diagnostic : seul un médecin peut le faire.

## Contenu

| Élément | Rôle |
|---|---|
| [`notebook/EnsembleLearning.ipynb`](notebook/EnsembleLearning.ipynb) | Analyse des données, fonctions de nettoyage, création des modèles et résultats |
| [`pipeline.py`](pipeline.py) | Préparation, entraînement, évaluation et comparaison avec l'article |
| `config/` | Règles de chaque jeu de données et scores publiés dans l'article |
| `results/` | Scores et prédictions lus par le notebook |
| `reports/` | [Rapport final](reports/Rapport_final.pdf), [rapport d'explicabilité](reports/Rapport_explicabilite.pdf) et contrôles de la préparation |
| `website/` | Site web Flask, autonome, avec ses cinq modèles |

## Installation

Python 3.13 est nécessaire.

```
git clone https://github.com/Adamminiaoui/ensemble-disease-prediction.git
cd ensemble-disease-prediction
python -m pip install -r requirements.txt
```

## Utilisation

**Le site web** est [en ligne](https://deep-thinkers.onrender.com). Pour le lancer en local, sans télécharger les données :

```
python -m pip install -r website/requirements.txt
python website/app.py
```

Ouvrir ensuite http://127.0.0.1:8000. Aucune réponse n'est enregistrée.

**La pipeline** a besoin des données (voir plus bas) :

```
python pipeline.py prepare     # nettoie et prépare les 16 jeux de données
python pipeline.py train       # règle et entraîne les 6 algorithmes
python pipeline.py original    # entraîne sur les données d'origine, pour l'article
python pipeline.py compare     # crée les tableaux lus par le notebook
```

**Le notebook** se lit directement sur GitHub. Pour le relancer, il faut les données et l'étape `prepare`.

## Résultats

Moyenne des 16 jeux de données nettoyés, sur le Test :

| Algorithme | Accuracy | F1 | AUC |
|---|---|---|---|
| Bagging | **82,3 %** | **77,6 %** | 88,6 % |
| Random Forest | 81,5 % | 74,2 % | 87,9 % |
| AdaBoost | 81,5 % | 75,9 % | 87,4 % |
| Gradient Boosting | 81,8 % | 75,9 % | 87,5 % |
| XGBoost | 80,0 % | 74,9 % | 88,2 % |
| Stacking | 81,8 % | 76,6 % | **89,0 %** |

Modèles choisis pour le site, par validation croisée :

| Famille | Données | Modèle | Accuracy (Test) |
|---|---|---|---|
| Cœur | D01 | Gradient Boosting | 90,8 % |
| Foie | D07 | Random Forest | 85,6 % |
| Diabète | D08 | Gradient Boosting | 90,2 % |
| Reins | D13 | AdaBoost | 98,8 % |
| Peau | D16 | Gradient Boosting | 98,6 % |

D07 compare deux cancers du foie (HCC et ICC). Il ne dit pas si une personne est malade, et un biais des données rend son score optimiste (rapport final, section 7.5).

## Avancement depuis la V0

| Étape | V0 | Maintenant |
|---|---|---|
| Nettoyage | Règles écrites dans le code | Règles dans `config/datasets.json`, doublons supprimés, une image par lésion pour D15 |
| Valeurs manquantes | Médiane ou valeur la plus fréquente | Random Forest et 5 plus proches voisins, appris sur le Train |
| Modélisation | Aucune | 6 algorithmes réglés par `GridSearchCV`, soit 96 modèles suivis avec MLflow |
| Évaluation | Aucune | Accuracy, F1, AUC, matrices de confusion et comparaison avec l'article |
| Interprétation | Aucune | Variables les plus utiles et rapport d'explicabilité pour tous |
| Déploiement | Aucun | Site web Flask avec 5 modèles, en ligne sur Render |

## Données

Les données ne sont pas dans ce dépôt : elles appartiennent à leurs auteurs. Pour relancer la pipeline, placer chaque fichier dans `data/original/` sous le nom indiqué.

| ID | Jeu de données | Fichier | Source |
|---|---|---|---|
| D01 | Heart Disease (Comprehensive) | `D01/heart_statlog_cleveland_hungary_final.csv` | [Kaggle](https://www.kaggle.com/datasets/sid321axn/heart-statlog-cleveland-hungary-final) |
| D02 | Heart Attack Possibility | `D02/D02_heart_attack.csv` | [UCI](https://doi.org/10.24432/C52P4X) |
| D03 | Heart Disease Dataset | `D03/heart.csv` | [Kaggle](https://www.kaggle.com/datasets/johnsmith88/heart-disease-dataset) |
| D04 | Heart Failure Prediction | `D04/heart_failure_clinical_records.csv` | [UCI](https://archive.ics.uci.edu/dataset/519/heart+failure+clinical+records) |
| D05 | Liver Disorders | `D05/liver_disorders_complet.csv` | [UCI](https://archive.ics.uci.edu/dataset/60/liver+disorders) |
| D06 | Indian Liver Patient | `D06/D06_indian_liver.csv` | [UCI](https://archive.ics.uci.edu/dataset/225/ilpd+indian+liver+patient+dataset) |
| D07 | COVID-19 Effect on Liver Cancer | `D07/covid-liver.csv` | [Kaggle](https://www.kaggle.com/datasets/fedesoriano/covid19-effect-on-liver-cancer-prediction-dataset) |
| D08 | Early-Stage Diabetes Risk | `D08/D08_early_diabetes.csv` | [UCI](https://archive.ics.uci.edu/dataset/529/early+stage+diabetes+risk+prediction+dataset) |
| D09 | Diabetes (Pima) | `D09/diabetes.csv` | [Kaggle](https://www.kaggle.com/abdallamahgoub/diabetes) |
| D10 | Diabetes Dataset 2019 | `D10/diabetes_dataset__2019.csv` | [Kaggle](https://www.kaggle.com/datasets/tigganeha4/diabetes-dataset-2019) |
| D11 | Diabetic Retinopathy Debrecen | `D11/messidor_features.arff` | [UCI](https://archive.ics.uci.edu/dataset/329/diabetic+retinopathy+debrecen) |
| D12 | Chronic Kidney Dataset | `D12/kidney_disease.csv` | [Kaggle](https://www.kaggle.com/datasets/mansoordaku/ckdisease) |
| D13 | Chronic Kidney Disease | `D13/new_model.csv` | [Kaggle](https://www.kaggle.com/datasets/abhia1999/chronic-kidney-disease) |
| D14 | Kidney Stone | `D14/kidney-stone-dataset.csv` | [Kaggle](https://www.kaggle.com/datasets/harshghadiya/kidneystone) |
| D15 | Skin Cancer HAM10000 | `D15/HAM10000_metadata.csv` | [Kaggle](https://www.kaggle.com/datasets/kmader/skin-cancer-mnist-ham10000) |
| D16 | Dermatology | `D16/D16_dermatology.csv` | [UCI](https://archive.ics.uci.edu/dataset/33/dermatology) |

Pour D15, ajouter aussi les dossiers d'images `HAM10000_images_part_1` et `HAM10000_images_part_2` dans `data/original/D15/`.

Les références scientifiques se trouvent dans le rapport final, section 10.
