"""
Pipeline du projet
==================
Elle CONSOMME le notebook : elle récupère ses fonctions simples et les applique aux 16 datasets.
Elle contient aussi les blocs difficiles : valeurs manquantes, images, encodage, contrôles, réglage des modèles.

    python pipeline.py prepare    1. prépare les données
    python pipeline.py train      2. entraîne et règle les 6 algorithmes (enregistrés dans MLflow)
    python pipeline.py original   3. entraîne les 6 algorithmes sur les données d'origine (comparaison avec l'article)
    python pipeline.py compare    4. crée les tableaux et les courbes lus par le notebook
    python pipeline.py            fait les 4 étapes

Un seul algorithme : python pipeline.py train --model bagging
"""
import argparse
import ast
import json
import os
import warnings
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

os.environ["PYTHONWARNINGS"] = "ignore"
os.environ["MLFLOW_DISABLE_AGENT_HINT"] = "1"
os.environ.setdefault("LOKY_MAX_CPU_COUNT", str(max(1, os.cpu_count() - 1)))   # calculs en parallèle
warnings.filterwarnings("ignore")

import matplotlib
matplotlib.use("Agg")                                      # graphiques enregistrés, pas affichés
import matplotlib.pyplot as plt
import cv2
import joblib
import mlflow
import nbformat
import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import (AdaBoostClassifier, BaggingClassifier, GradientBoostingClassifier,
                              RandomForestClassifier, RandomForestRegressor, StackingClassifier)
from sklearn.impute import KNNImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import ConfusionMatrixDisplay, average_precision_score, roc_curve
from sklearn.metrics.pairwise import nan_euclidean_distances
from sklearn.model_selection import GridSearchCV, RepeatedStratifiedKFold, StratifiedKFold, train_test_split
from sklearn.preprocessing import LabelEncoder, OneHotEncoder, OrdinalEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

# ------------------------------------------------------------------ Réglages
RANDOM_STATE = 42
MAX_GAP = 0.05                                             # écart Train - validation autorisé
PROJECT_DIR = Path(__file__).resolve().parent
RAW_DIR = PROJECT_DIR / "data" / "original"
CLEANED_DIR = PROJECT_DIR / "data" / "cleaned"
PREPARED_DIR = PROJECT_DIR / "data" / "prepared"
REPORTS_DIR = PROJECT_DIR / "reports"
RESULTS_DIR = PROJECT_DIR / "results"
MODELS_DIR = PROJECT_DIR / "saved_models"
IMAGE_FEATURES = CLEANED_DIR / "D15_image_features.csv"
ORIGINAL_IMAGE_FEATURES = CLEANED_DIR / "D15_original_image_features.csv"
RESULTS_FILE = RESULTS_DIR / "all_results.csv"               # données nettoyées : modèles finaux
ORIGINAL_FILE = RESULTS_DIR / "original_data_results.csv"     # données d'origine : comparaison avec l'article

CONFIG = json.loads((PROJECT_DIR / "config" / "datasets.json").read_text(encoding="utf-8"))
ARTICLE = json.loads((PROJECT_DIR / "config" / "article_metrics.json").read_text(encoding="utf-8"))

# Nos algorithmes → leur nom dans l'article (Classical Boosting n'y est pas défini : Gradient Boosting est le plus proche)
ALGORITHMS = {"bagging": "classical_bagging", "random_forest": "random_forest", "adaboost": "adaboost",
              "gradient_boosting": "classical_boosting", "xgboost": "xgboost", "stacking": "stacking"}


# ------------------------------------------------------------------ 0. Les fonctions du notebook
def load_notebook_functions():
    # On garde seulement les imports et les fonctions du notebook (pas les démonstrations)
    cells = nbformat.read(PROJECT_DIR / "notebooks" / "EnsembleLearning.ipynb", as_version=4).cells
    functions = {"CONFIG": CONFIG, "RANDOM_STATE": RANDOM_STATE, "RAW_DIR": RAW_DIR}
    for cell in cells:
        if cell.cell_type == "code":
            code = ast.parse(cell.source)
            code.body = [part for part in code.body if isinstance(part, (ast.Import, ast.ImportFrom, ast.FunctionDef))]
            exec(compile(code, "notebook", "exec"), functions)
    return SimpleNamespace(**functions)


notebook = load_notebook_functions()                       # ensuite : notebook.clean_dataset(...), etc.


# ------------------------------------------------------------------ 1. Bloc difficile : remplir les valeurs manquantes
def get_feature_types(dataset_id, X):
    # Sépare les colonnes numériques et les catégories
    config = CONFIG[dataset_id]
    categorical = [c for c in X if c in config["categorical"] or c in config["ordinal"] or X[c].dtype == object]
    return [c for c in X if c not in categorical], categorical


def encode(data, categorical):
    # Catégories → colonnes 0 / 1
    return pd.get_dummies(data, columns=[c for c in categorical if c in data], dtype=float).astype(float)


def guess_with_forest(train, patients, col, categorical):
    # Avis 1 : une forêt apprend avec les patients dont la valeur est connue
    known = train[col].notna()
    X = encode(train.drop(columns=col), categorical)
    X_patients = encode(patients.drop(columns=col), categorical).reindex(columns=X.columns, fill_value=0)
    forest = RandomForestClassifier if col in categorical else RandomForestRegressor
    forest = forest(n_estimators=100, random_state=RANDOM_STATE, n_jobs=-1).fit(X[known], train.loc[known, col])
    return forest.predict(X_patients)


def guess_with_neighbors(train, patients, col, categorical):
    # Avis 2 : les 5 patients du Train les plus proches
    known = train[col].notna()
    X = encode(train.drop(columns=col), categorical)
    X_patients = encode(patients.drop(columns=col), categorical).reindex(columns=X.columns, fill_value=0)
    scaler = StandardScaler().fit(X)
    X, X_patients = scaler.transform(X), scaler.transform(X_patients)
    if col not in categorical:                     # nombre : moyenne des 5 voisins
        knn = KNNImputer(n_neighbors=5).fit(np.column_stack([X, train[col]]))
        return knn.transform(np.column_stack([X_patients, patients[col]]))[:, -1]
    closest = nan_euclidean_distances(X_patients, X[known]).argsort(axis=1)[:, :5]
    votes = train.loc[known, col].to_numpy()[closest]           # catégorie : vote des 5 voisins
    return [Counter(vote).most_common(1)[0][0] for vote in votes]


def hybrid_impute(X_train, X_test, categorical, integer=()):
    # Remplit chaque colonne incomplète ; renvoie aussi les avis, pour pouvoir les vérifier
    X_train, X_test, guesses = X_train.copy(), X_test.copy(), {}
    for col in X_train.columns:
        parts = []
        for data in (X_train, X_test):
            patients = data[data[col].isna()]
            if len(patients):
                parts.append(pd.DataFrame({"Random Forest": guess_with_forest(X_train, patients, col, categorical),
                                           "KNN": guess_with_neighbors(X_train, patients, col, categorical)},
                                          index=patients.index))
        if not parts:
            continue
        guess = pd.concat(parts)
        guess["Hybride"] = guess["Random Forest"] if col in categorical else guess.mean(axis=1)
        if col in integer:
            guess["Hybride"] = guess["Hybride"].round()
        X_train[col] = X_train[col].fillna(guess["Hybride"])
        X_test[col] = X_test[col].fillna(guess["Hybride"])
        guesses[col] = guess
    return X_train, X_test, guesses


def evaluate_imputation(X_train, categorical):
    # Cache 10 % des valeurs connues, puis mesure l'erreur de chaque méthode
    rng = np.random.default_rng(RANDOM_STATE)
    masked, hidden, rows = X_train.copy(), {}, []
    for col in X_train.columns:
        known = X_train.index[X_train[col].notna()]
        if len(known) >= 20:
            hidden[col] = rng.choice(known, size=int(0.10 * len(known)), replace=False)
            masked.loc[hidden[col], col] = np.nan
    _, _, guesses = hybrid_impute(masked, masked.iloc[:0], categorical)

    for col, patients in hidden.items():
        truth = X_train.loc[patients, col]
        for method, guess in guesses[col].loc[patients].items():
            row = {"variable": col, "méthode": method}
            if col in categorical:
                row["Accuracy"] = (guess == truth).mean()
            else:                                  # erreur divisée par l'écart-type, pour comparer les variables
                error = (guess - truth) / (X_train[col].std() or 1)
                row["MAE"], row["RMSE"] = error.abs().mean(), np.sqrt((error ** 2).mean())
            rows.append(row)
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ 2. Bloc difficile : décrire les images de peau (D15)
# Les algorithmes ne lisent pas les images : on les décrit avec des nombres (forme, bord, couleurs, texture)
def describe_image(path):
    # Décrit une image de peau avec des nombres : forme, bord, couleurs et texture de la lésion
    image = cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_COLOR)
    image = cv2.resize(image, (200, 150), interpolation=cv2.INTER_AREA)
    gray = cv2.GaussianBlur(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY), (5, 5), 0)

    # La lésion = la plus grande zone sombre proche du centre de l'image
    _, dark = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    count, labels, stats, centers = cv2.connectedComponentsWithStats(dark)
    lesion = np.ones(gray.shape, bool)
    if count > 1:
        distance = np.hypot(centers[1:, 0] - 100, centers[1:, 1] - 75)
        lesion = labels == 1 + np.argmin(distance / np.sqrt(stats[1:, cv2.CC_STAT_AREA]))
    skin = ~lesion if (~lesion).any() else lesion

    # Forme : taille, irrégularité du bord, asymétrie
    contours, _ = cv2.findContours(lesion.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    contour = max(contours, key=cv2.contourArea)
    rows, cols = np.nonzero(lesion)
    box = lesion[rows.min():rows.max() + 1, cols.min():cols.max() + 1]
    features = {"area": lesion.mean(),
                "border": cv2.arcLength(contour, True) ** 2 / (4 * np.pi * lesion.sum()),
                "solidity": cv2.contourArea(contour) / max(cv2.contourArea(cv2.convexHull(contour)), 1),
                "asymmetry_h": (box != box[:, ::-1]).sum() / lesion.sum(),
                "asymmetry_v": (box != box[::-1]).sum() / lesion.sum(),
                "ratio": box.shape[1] / box.shape[0]}

    # Couleurs : dans la lésion, autour, et la différence entre les deux
    spaces = {"rgb": cv2.COLOR_BGR2RGB, "hsv": cv2.COLOR_BGR2HSV, "lab": cv2.COLOR_BGR2LAB}
    for name, code in spaces.items():
        converted = cv2.cvtColor(image, code).astype(float)
        for i in range(3):
            inside, outside = converted[:, :, i][lesion], converted[:, :, i][skin]
            features.update({f"{name}{i}_mean": inside.mean(), f"{name}{i}_std": inside.std(),
                             f"{name}{i}_skin": outside.mean(), f"{name}{i}_diff": inside.mean() - outside.mean(),
                             f"{name}{i}_p10": np.percentile(inside, 10), f"{name}{i}_p90": np.percentile(inside, 90)})

    # Texture : différences entre pixels voisins ; puis une miniature 6 x 6 de l'image
    detail = gray.astype(float)
    features["texture_h"] = np.abs(np.diff(detail, axis=1)).mean()
    features["texture_v"] = np.abs(np.diff(detail, axis=0)).mean()
    small = cv2.resize(cv2.cvtColor(image, cv2.COLOR_BGR2LAB), (6, 6), interpolation=cv2.INTER_AREA)
    features.update({f"pixel{i}": value for i, value in enumerate(small.reshape(-1))})
    return features


def save_features(raw_folder, image_ids, output_file):
    paths = {path.stem: path for path in raw_folder.glob("HAM10000_images_part_*/*.jpg")}
    features = joblib.Parallel(n_jobs=-1)(joblib.delayed(describe_image)(paths[i]) for i in image_ids)
    pd.DataFrame(features).to_csv(output_file, index=False)
    print(f"D15 : {len(features)} images décrites par {len(features[0])} nombres")


def extract_image_features(raw_folder, cleaned_file, output_file):
    # Une ligne par lésion, dans le même ordre que le fichier nettoyé
    metadata = pd.read_csv(raw_folder / "HAM10000_metadata.csv")
    kept = metadata.drop(columns=["image_id", "dx_type"]).drop_duplicates().drop_duplicates(subset="lesion_id")
    kept = metadata.loc[kept.index]
    assert list(kept["dx"]) == list(pd.read_csv(cleaned_file)["dx"]), "images et lignes non alignées"

    save_features(raw_folder, kept["image_id"], output_file)


def extract_original_features(raw_folder, output_file):
    # Toutes les images, dans l'ordre du fichier d'origine (comparaison avec l'article)
    save_features(raw_folder, pd.read_csv(raw_folder / "HAM10000_metadata.csv")["image_id"], output_file)


# ------------------------------------------------------------------ 3. Bloc difficile : encoder, standardiser, vérifier
def build_preprocessor(dataset_id, X):
    # Standardise les nombres et encode les catégories
    numeric, categorical = get_feature_types(dataset_id, X)
    order = CONFIG[dataset_id]["ordinal"]          # catégories qui ont un ordre (faible < normal < élevé)
    ordinal = [c for c in categorical if c in order]
    nominal = [c for c in categorical if c not in order]
    return ColumnTransformer([
        ("numeric", StandardScaler(), numeric),
        ("nominal", OneHotEncoder(handle_unknown="ignore", sparse_output=False), nominal),
        ("ordinal", OrdinalEncoder(categories=[order[c] for c in ordinal], handle_unknown="use_encoded_value",
                                   unknown_value=-1), ordinal)])


def prepare_dataset(dataset_id, X_train, X_test, y_train):
    # Tout est appris sur le Train, puis appliqué au Test
    preprocessor = build_preprocessor(dataset_id, X_train).fit(X_train)
    names = preprocessor.get_feature_names_out()
    X_train_ready = pd.DataFrame(preprocessor.transform(X_train), columns=names)
    X_test_ready = pd.DataFrame(preprocessor.transform(X_test), columns=names)
    if notebook.needs_smote(y_train):
        X_train_ready, y_train = SMOTE(random_state=RANDOM_STATE).fit_resample(X_train_ready, y_train)
    return X_train_ready, X_test_ready, y_train.reset_index(drop=True)


def validate_data(dataset_id, X_train, X_train_full, X_train_ready, X_test_ready, y_train_ready, y_test):
    # Renvoie {contrôle : Vrai / Faux}
    config, known = CONFIG[dataset_id], X_train.notna()
    return {
        "0 valeur manquante": not X_train_ready.isna().any().any() and not X_test_ready.isna().any().any(),
        "mêmes colonnes Train / Test": list(X_train_ready) == list(X_test_ready),
        "que des nombres": all(pd.api.types.is_numeric_dtype(dtype) for dtype in X_train_ready.dtypes),
        "bon nombre de réponses": len(X_train_ready) == len(y_train_ready) and len(X_test_ready) == len(y_test),
        "cible absente des variables": config["target"] not in X_train,
        "colonnes à fuite absentes": not any(col in X_train for col in config["drop"]),
        "classes du Test vues au Train": set(y_test) <= set(y_train_ready),
        "valeurs connues inchangées": (X_train_full[known] == X_train[known]).sum().sum() == known.sum().sum(),
    }


# ------------------------------------------------------------------ 4. Préparer les 16 datasets
def prepare():
    # Applique toutes les étapes à chaque dataset (notebook.xxx = fonction du notebook)
    CLEANED_DIR.mkdir(parents=True, exist_ok=True)
    report, quality = [], []
    for dataset_id, config in CONFIG.items():
        # 1. Charger le fichier original
        raw = notebook.load_dataset(dataset_id)

        # 2. Nettoyer : doublons, colonnes inutiles ou à fuite, valeurs impossibles
        cleaned = notebook.clean_dataset(dataset_id, raw)

        # 3. Séparer : 80 % Train, 20 % Test
        X_train, X_test, y_train, y_test = notebook.split_data(dataset_id, cleaned)

        # 4. Remplir les valeurs manquantes : Random Forest + KNN
        _, categorical = get_feature_types(dataset_id, X_train)
        X_train_full, X_test_full, _ = hybrid_impute(X_train, X_test, categorical, config["integer"])
        quality.append(evaluate_imputation(X_train, categorical).assign(ID=dataset_id))

        # 5. Préparer : encodage, standardisation, SMOTE si nécessaire
        X_train_ready, X_test_ready, y_train_ready = prepare_dataset(dataset_id, X_train_full, X_test_full, y_train)

        # 6. Vérifier la qualité
        checks = validate_data(dataset_id, X_train, X_train_full, X_train_ready, X_test_ready, y_train_ready, y_test)

        # 7. Sauvegarder
        folder = PREPARED_DIR / dataset_id
        folder.mkdir(parents=True, exist_ok=True)
        cleaned.to_csv(CLEANED_DIR / f"{dataset_id}_cleaned.csv", index=False, encoding="utf-8-sig")
        files = {"X_train": X_train_ready, "X_test": X_test_ready, "y_train": y_train_ready, "y_test": y_test,
                 "X_train_imputed": X_train_full, "X_test_imputed": X_test_full, "y_train_imputed": y_train}
        for name, data in files.items():
            data.to_csv(folder / f"{name}.csv", index=False, encoding="utf-8-sig")

        report.append({"ID": dataset_id, "Lignes brutes": len(raw), "Lignes nettoyées": len(cleaned),
                       "Train": len(X_train), "Test": len(X_test),
                       "Valeurs imputées": int(X_train.isna().sum().sum() + X_test.isna().sum().sum()),
                       "Contrôles": f"{sum(checks.values())}/{len(checks)}"})

    # D15 : les images sont décrites par des nombres
    extract_image_features(RAW_DIR / "D15", CLEANED_DIR / "D15_cleaned.csv", IMAGE_FEATURES)
    report = pd.DataFrame(report).set_index("ID")
    report.to_csv(REPORTS_DIR / "preparation_report.csv", encoding="utf-8-sig")
    print(report.to_string())

    # Qualité des valeurs remplies (10 % des valeurs connues ont été cachées puis devinées)
    quality = pd.concat(quality)
    quality.to_csv(REPORTS_DIR / "imputation_evaluation.csv", index=False, encoding="utf-8-sig")
    print("\n", quality.groupby("méthode")[["MAE", "RMSE", "Accuracy"]].mean().round(3).to_string())


def load_data(dataset_id):
    # Lit les données préparées ; les classes deviennent 0, 1, 2...
    folder = PREPARED_DIR / dataset_id
    X_train, X_test = pd.read_csv(folder / "X_train_imputed.csv"), pd.read_csv(folder / "X_test_imputed.csv")
    y_train, y_test = pd.read_csv(folder / "y_train_imputed.csv").iloc[:, 0], pd.read_csv(folder / "y_test.csv").iloc[:, 0]

    if dataset_id == "D15":                                # on ajoute la description des images
        images = pd.read_csv(IMAGE_FEATURES)
        train, test, y1, y2 = notebook.split_data("D15", pd.read_csv(CLEANED_DIR / "D15_cleaned.csv"))
        assert list(y1) == list(y_train) and list(y2) == list(y_test), "séparation Train/Test différente"
        X_train = X_train.join(images.loc[train.index].reset_index(drop=True))
        X_test = X_test.join(images.loc[test.index].reset_index(drop=True))

    encoder = LabelEncoder().fit(y_train)
    return X_train, X_test, pd.Series(encoder.transform(y_train)), encoder.transform(y_test), list(encoder.classes_)


# ------------------------------------------------------------------ 5. Les 6 algorithmes
def get_models():
    # Pour chaque algorithme : (modèle créé dans le notebook, listes de réglages à essayer)
    logistic = LogisticRegression(max_iter=3000)
    return {
        "bagging": (notebook.create_bagging(),
                    [{"estimator__max_depth": [3, 5, None], "estimator__min_samples_leaf": [2, 5, 10],
                      "max_samples": [0.5, 0.8], "max_features": [0.5, 0.8]},
                     {"estimator": [logistic], "n_estimators": [30], "estimator__C": [0.1, 1.0], "max_features": [0.6, 1.0]}]),
        "random_forest": (notebook.create_random_forest(),
                          [{"max_depth": [2, 3, 5, 8, None], "min_samples_leaf": [2, 5, 10], "max_features": ["sqrt", 0.3]}]),
        "adaboost": (notebook.create_adaboost(),
                     [{"estimator__max_depth": [1, 2, 4], "estimator__max_features": ["sqrt", None],
                       "learning_rate": [0.1, 0.5], "n_estimators": [50, 150]}]),
        "gradient_boosting": (notebook.create_gradient_boosting(),
                              [{"max_depth": [1, 2, 3], "learning_rate": [0.03, 0.1], "n_estimators": [50, 150]}]),
        "xgboost": (notebook.create_xgboost(),
                    [{"max_depth": [1, 2, 4], "learning_rate": [0.03, 0.1], "n_estimators": [50, 200], "reg_lambda": [1, 10]}]),
        "stacking": (notebook.create_stacking(),
                     [{"random_forest__max_depth": [2, 5], "xgboost__max_depth": [1, 3],
                       "final_estimator__C": [0.1, 1.0]}]),
    }


def choose_settings(results):
    # Contre le surapprentissage : le meilleur score de validation parmi les réglages où l'écart
    # Train - validation est petit (5 points au maximum)
    results = pd.DataFrame(results)
    gap = results["mean_train_score"] - results["mean_test_score"]
    no_overfitting = results[gap <= MAX_GAP]
    return no_overfitting["mean_test_score"].idxmax() if len(no_overfitting) else gap.idxmin()


def tune(dataset_id, model_name, X_train, y_train):
    # Validation croisée sur le Train : le Test n'est jamais utilisé ici
    model, grids = get_models()[model_name]
    grids = [{f"model__{name}": values for name, values in grid.items()} for grid in grids]
    if notebook.needs_smote(y_train) and len(y_train) < 2000:       # SMOTE est essayé (trop lent pour D15)
        for grid in grids:
            grid["smote"] = ["passthrough", SMOTE(random_state=RANDOM_STATE)]

    pipeline = Pipeline([("preparation", build_preprocessor(dataset_id, X_train)),
                         ("smote", "passthrough"), ("model", model)])
    repeats = 3 if len(y_train) < 500 else 1               # petits datasets : on répète pour un score plus stable
    cv = RepeatedStratifiedKFold(n_splits=5, n_repeats=repeats, random_state=RANDOM_STATE)
    search = GridSearchCV(pipeline, grids, scoring="accuracy", cv=cv, n_jobs=-1,
                          return_train_score=True, refit=choose_settings).fit(X_train, y_train)

    best = pd.DataFrame(search.cv_results_).loc[search.best_index_]
    scores = {"train_accuracy": best["mean_train_score"], "cv_accuracy": best["mean_test_score"],
              "overfitting_gap": best["mean_train_score"] - best["mean_test_score"]}
    params = {name.replace("model__", ""): str(value) for name, value in search.best_params_.items()}
    return search.best_estimator_, scores, params


# ------------------------------------------------------------------ 6. Évaluer et enregistrer
def open_experiment(name):
    if mlflow.get_experiment_by_name(name) is None:
        mlflow.create_experiment(name, artifact_location=(PROJECT_DIR / "mlartifacts").as_uri())
    mlflow.set_experiment(name)


def evaluate(model, X_test, y_test):
    # Métriques du notebook + AUPRC (aussi présente dans l'article)
    scores = notebook.evaluate_model(model, X_test, y_test)
    proba = model.predict_proba(X_test)
    binary = proba.shape[1] == 2
    scores["auprc"] = average_precision_score(y_test if binary else pd.get_dummies(y_test), proba[:, 1] if binary else proba)
    return scores


def save_to_mlflow(dataset_id, model_name, model, X_test, y_test, scores, params):
    # Un "run" par modèle et par dataset : réglages, scores et matrice de confusion
    name, article = f"{model_name}_{dataset_id}", ALGORITHMS[model_name]
    if article:
        scores = {**scores, "article_accuracy": ARTICLE["accuracy"][dataset_id][article] / 100,
                  "article_roc_auc": ARTICLE["roc_auc"][dataset_id][article] / 100}
    for old in mlflow.search_runs(filter_string=f"run_name = '{name}'", output_format="list"):
        mlflow.delete_run(old.info.run_id)                 # un seul résultat par modèle et par dataset
    with mlflow.start_run(run_name=name):
        mlflow.set_tag("disease_dataset", CONFIG[dataset_id]["name"])
        mlflow.log_params({"dataset": dataset_id, "model": model_name, **params})
        mlflow.log_metrics(scores)
        display = ConfusionMatrixDisplay.from_predictions(y_test, model.predict(X_test), cmap="Blues", colorbar=False)
        display.ax_.set_title(f"{model_name} – {dataset_id}")
        mlflow.log_figure(display.figure_, "confusion_matrix.png")
        plt.close()


def train(model_names):
    # Pour chaque algorithme et chaque dataset : régler → évaluer sur le Test → sauvegarder
    open_experiment("disease_prediction")
    for model_name in model_names:
        rows = []
        for dataset_id in CONFIG:
            X_train, X_test, y_train, y_test, classes = load_data(dataset_id)
            model, scores, params = tune(dataset_id, model_name, X_train, y_train)
            scores = {**scores, **evaluate(model, X_test, y_test)}
            save_to_mlflow(dataset_id, model_name, model, X_test, y_test, scores, params)
            (MODELS_DIR / dataset_id).mkdir(parents=True, exist_ok=True)
            joblib.dump({"model": model, "classes": classes}, MODELS_DIR / dataset_id / f"{model_name}_tuned.joblib", compress=3)
            rows.append({"ID": dataset_id, "model": model_name, **scores, "params": json.dumps(params)})

        results = pd.DataFrame(rows)
        print(f"{model_name:18s} accuracy = {results['accuracy'].mean():.3f}   ROC-AUC = {results['roc_auc'].mean():.3f}", flush=True)
        if RESULTS_FILE.exists():                          # on remplace seulement les résultats de cet algorithme
            previous = pd.read_csv(RESULTS_FILE)
            results = pd.concat([previous[previous["model"] != model_name], results])
        results.to_csv(RESULTS_FILE, index=False, encoding="utf-8-sig")


# ------------------------------------------------------------------ 7. Données d'origine (comparaison avec l'article)
IDENTIFIERS = ["id", "Unnamed: 0", "image_id", "lesion_id"]       # numéros et noms : aucune valeur médicale


def load_original_data(dataset_id):
    # Données sans nettoyage : toutes les lignes ; les textes deviennent des codes.
    # On retire seulement les identifiants et les colonnes qui donnent déjà la réponse ("drop" dans la configuration).
    # Exception : D04 garde "time" (durée de suivi), ce qui rend son score trop optimiste.
    # Ces scores servent seulement à la comparaison avec l'article, jamais à choisir le modèle final.
    config = CONFIG[dataset_id]
    df = notebook.prepare_target(notebook.clean_text(notebook.load_dataset(dataset_id), config), config)
    leaks = [] if dataset_id == "D04" else list(config["drop"])
    X, y = df.drop(columns=[config["target"], *IDENTIFIERS, *leaks], errors="ignore"), LabelEncoder().fit_transform(df[config["target"]])
    for col in X.select_dtypes(exclude="number"):
        numbers = pd.to_numeric(X[col], errors="coerce")
        is_number = numbers.notna().sum() == X[col].notna().sum()
        X[col] = numbers if is_number else X[col].astype("category").cat.codes.replace(-1, np.nan)
    X = X.dropna(axis=1, how="all").astype(float)
    if dataset_id == "D15":                                # on ajoute la description des images, comme pour les modèles finaux
        if not ORIGINAL_IMAGE_FEATURES.exists():
            extract_original_features(RAW_DIR / "D15", ORIGINAL_IMAGE_FEATURES)
        images = pd.read_csv(ORIGINAL_IMAGE_FEATURES)
        assert len(X) == len(images), "images et lignes non alignées"
        X = X.reset_index(drop=True).join(images)
    return X, y


def get_original_models():
    # Pour chaque algorithme : (modèle, réglages à essayer). Seulement des petits arbres, pour ne pas mémoriser les patients.
    tree = DecisionTreeClassifier(min_samples_leaf=5, random_state=RANDOM_STATE)
    logistic = LogisticRegression(max_iter=3000)
    forest = RandomForestClassifier(n_estimators=300, max_depth=4, min_samples_leaf=5, random_state=RANDOM_STATE)
    xgboost = XGBClassifier(n_estimators=100, learning_rate=0.1, max_depth=2, subsample=0.8, min_child_weight=5,
                            random_state=RANDOM_STATE, n_jobs=1)
    boosting = GradientBoostingClassifier(n_estimators=100, subsample=0.8, max_features="sqrt", min_samples_leaf=10,
                                          random_state=RANDOM_STATE)
    return {
        "bagging": (BaggingClassifier(tree, n_estimators=200, random_state=RANDOM_STATE),
                    {"estimator__max_depth": [2, 3, 4], "max_features": [0.6, 1.0]}),
        "random_forest": (forest, {"max_depth": [2, 3, 4], "max_features": ["sqrt", 0.5]}),
        "adaboost": (AdaBoostClassifier(tree, n_estimators=100, algorithm="SAMME", random_state=RANDOM_STATE),
                     {"estimator__max_depth": [1, 2, 3], "learning_rate": [0.1, 0.5]}),
        "gradient_boosting": (boosting, {"max_depth": [1, 2, 3], "learning_rate": [0.03, 0.1]}),
        "xgboost": (xgboost, {"max_depth": [1, 2, 3], "learning_rate": [0.03, 0.1]}),
        "stacking": (StackingClassifier([("random_forest", forest), ("xgboost", xgboost), ("logistic", logistic)],
                                        final_estimator=logistic, cv=5),
                     {"random_forest__max_depth": [2, 4], "xgboost__max_depth": [1, 3]}),
    }


def tune_original(model_name, X_train, y_train):
    # Même règle que les modèles finaux : validation croisée sur le Train, écart Train - validation de 5 points au maximum
    model, grid = get_original_models()[model_name]
    steps = Pipeline([("imputer", KNNImputer(n_neighbors=5)), ("scaler", StandardScaler()), ("model", model)])
    search = GridSearchCV(steps, {f"model__{name}": values for name, values in grid.items()}, scoring="accuracy",
                          cv=StratifiedKFold(5, shuffle=True, random_state=RANDOM_STATE), n_jobs=-1,
                          return_train_score=True, refit=choose_settings).fit(X_train, y_train)
    best = pd.DataFrame(search.cv_results_).loc[search.best_index_]
    scores = {"train_accuracy": best["mean_train_score"], "cv_accuracy": best["mean_test_score"],
              "overfitting_gap": best["mean_train_score"] - best["mean_test_score"]}
    return search.best_estimator_, scores, {name.replace("model__", ""): str(value) for name, value in search.best_params_.items()}


def train_original(model_names, dataset_ids):
    # Le Test des petits datasets contient peu de patients : on fait la moyenne de 5 séparations Train / Test
    open_experiment("article_comparison")
    for dataset_id in dataset_ids:
        X, y = load_original_data(dataset_id)
        n_splits, rows = 5 if len(X) < 2000 else 1, []
        for model_name in model_names:
            runs = []
            for split in range(n_splits):
                X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, stratify=y, random_state=RANDOM_STATE + split)
                model, scores, params = tune_original(model_name, X_train, y_train)
                runs.append({**scores, **evaluate(model, X_test, y_test)})
            scores = pd.DataFrame(runs).mean().to_dict()
            # Dans MLflow : scores moyens ; réglages et matrice de confusion de la dernière séparation
            save_to_mlflow(dataset_id, model_name, model, X_test, y_test, scores, {"data": "original", "splits": n_splits, **params})
            rows.append({"ID": dataset_id, "model": model_name, "splits": n_splits, **scores, "params": json.dumps(params)})
        print(dataset_id, {row["model"]: round(100 * row["accuracy"], 1) for row in rows}, flush=True)

        results = pd.DataFrame(rows)
        if ORIGINAL_FILE.exists():                         # on remplace seulement ce dataset et ces algorithmes
            previous = pd.read_csv(ORIGINAL_FILE)
            results = pd.concat([previous[(previous["ID"] != dataset_id) | ~previous["model"].isin(model_names)], results])
        results.sort_values(["ID", "model"]).to_csv(ORIGINAL_FILE, index=False, encoding="utf-8-sig")


# ------------------------------------------------------------------ 8. Comparer avec l'article
GRID = np.linspace(0, 1, 201)                              # taux de fausses alertes, de 0 à 1


def roc_points(y_test, proba):
    # Courbe ROC lue sur 201 points ; avec plus de 2 classes : moyenne des courbes "une classe contre les autres"
    classes = [1] if proba.shape[1] == 2 else range(proba.shape[1])
    curves = [roc_curve(y_test == k, proba[:, k])[:2] for k in classes]
    return np.mean([np.interp(GRID, fpr, tpr) for fpr, tpr in curves], axis=0)


def average_roc():
    # Une courbe ROC par algorithme : la moyenne de ses courbes sur les 16 datasets
    curves = {model_name: [] for model_name in ALGORITHMS}
    for dataset_id in CONFIG:
        _, X_test, _, y_test, _ = load_data(dataset_id)
        for model_name in ALGORITHMS:
            model = joblib.load(MODELS_DIR / dataset_id / f"{model_name}_tuned.joblib")["model"]
            curves[model_name].append(roc_points(y_test, model.predict_proba(X_test)))
    table = pd.DataFrame({model_name: np.mean(values, axis=0) for model_name, values in curves.items()}, index=GRID)
    table = pd.concat([pd.DataFrame(0.0, index=[0.0], columns=table.columns), table])      # départ en (0, 0)
    table.rename_axis("fausses_alertes").to_csv(RESULTS_DIR / "roc_curves.csv", encoding="utf-8-sig")


def compare():
    # Même base que l'article : les données d'origine
    ours = 100 * pd.read_csv(ORIGINAL_FILE).groupby("model")[["accuracy", "precision", "recall", "f1", "roc_auc", "auprc"]].mean()
    article = pd.DataFrame({model: {metric: pd.DataFrame(ARTICLE[metric]).T[name].mean() for metric in ours}
                            for model, name in ALGORITHMS.items() if name}).T
    table = pd.concat({"nous": ours, "article": article}, axis=1).swaplevel(axis=1)
    table = table[[(metric, who) for metric in ours for who in ("nous", "article")]].reindex(list(ALGORITHMS)).round(1)
    table.to_csv(RESULTS_DIR / "comparison.csv", encoding="utf-8-sig")

    # Modèles finaux (données nettoyées). Le meilleur est choisi avec la validation croisée, jamais avec le Test
    results = pd.read_csv(RESULTS_FILE)
    best = results.loc[results.groupby("ID")["cv_accuracy"].idxmax(),
                       ["ID", "model", "cv_accuracy", "overfitting_gap", "accuracy", "f1", "roc_auc"]]
    best.to_csv(RESULTS_DIR / "best_models.csv", index=False, encoding="utf-8-sig")

    # Réponses du meilleur modèle sur le Test (lues par le notebook)
    predictions = []
    for dataset_id, model_name in zip(best["ID"], best["model"]):
        _, X_test, _, y_test, classes = load_data(dataset_id)
        model = joblib.load(MODELS_DIR / dataset_id / f"{model_name}_tuned.joblib")["model"]
        predictions.append(pd.DataFrame({"ID": dataset_id, "réel": [classes[i] for i in y_test],
                                         "prédit": [classes[i] for i in model.predict(X_test)]}))
    pd.concat(predictions).to_csv(RESULTS_DIR / "best_predictions.csv", index=False, encoding="utf-8-sig")
    average_roc()

    fig, axes = plt.subplots(1, 2, figsize=(14, 4.5), sharey=True)
    for ax, metric, title in zip(axes, ["accuracy", "roc_auc"], ["Accuracy", "ROC-AUC"]):
        table[metric].plot(kind="bar", ax=ax, rot=20, ylim=(50, 100), color=["steelblue", "lightgray"], width=0.75,
                           title=f"{title} moyenne, données d'origine (%)", xlabel="")
        for bars in ax.containers:
            ax.bar_label(bars, fmt="%.0f", fontsize=9)
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "comparison.png", dpi=100)
    plt.close(fig)
    print(table.to_string(), "\n\n", best.round(3).to_string(index=False))


# ------------------------------------------------------------------ Lancement
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Pipeline de prédiction de maladies")
    parser.add_argument("step", nargs="?", default="all", choices=["all", "prepare", "train", "original", "compare"])
    parser.add_argument("--model", default="all", choices=["all", *ALGORITHMS])
    parser.add_argument("--dataset", default="all", choices=["all", *CONFIG], help="seulement pour l'étape original")
    args = parser.parse_args()

    mlflow.set_tracking_uri(f"sqlite:///{(PROJECT_DIR / 'mlflow.db').as_posix()}")

    if args.step in ("all", "prepare"):
        prepare()
    model_names = list(ALGORITHMS) if args.model == "all" else [args.model]
    if args.step in ("all", "train"):
        train(model_names)
    if args.step in ("all", "original"):
        train_original(model_names, CONFIG if args.dataset == "all" else [args.dataset])
    if args.step in ("all", "compare"):
        compare()
