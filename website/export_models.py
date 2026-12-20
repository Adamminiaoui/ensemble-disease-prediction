"""Puts in website/models the 5 models of the project, with what the site needs to use them.

Run it again after a new training: python website/export_models.py
"""
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.impute import KNNImputer
from sklearn.preprocessing import StandardScaler

from questions import CHECKS

PROJECT = Path(__file__).resolve().parent.parent
MODELS = Path(__file__).resolve().parent / "models"


def typical(patients, questions):
    """The most common answers of these patients."""
    return {col: patients[col].median() if isinstance(answers, tuple) else patients[col].mode()[0] for col, _, _, answers in questions}


def liver_fillers(asked):
    """The missing values step of pipeline.py, learned once: one forest (and the 5 closest patients for numbers) per column."""
    sys.path.insert(0, str(PROJECT))
    import pipeline
    X = pipeline.notebook.split_data("D07", pd.read_csv(PROJECT / "data" / "cleaned" / "D07_cleaned.csv"))[0].copy()
    _, categorical = pipeline.get_feature_types("D07", X)
    fillers = []
    for col in X:
        missing, known = X[X[col].isna()], X[col].notna()
        if col not in asked:
            encoded = pipeline.encode(X.drop(columns=col), categorical)
            forest = RandomForestClassifier if col in categorical else RandomForestRegressor
            forest = forest(n_estimators=100, random_state=pipeline.RANDOM_STATE).fit(encoded[known], X.loc[known, col])
            filler = {"column": col, "categorical": [c for c in categorical if c != col], "inputs": list(encoded), "forest": forest}
            if col not in categorical:
                filler["scaler"] = StandardScaler().fit(encoded)
                filler["neighbors"] = KNNImputer(n_neighbors=5).fit(np.column_stack([filler["scaler"].transform(encoded), X[col]]))
            fillers.append(filler)
        if len(missing):                                     # the next columns learn from the completed one, as in pipeline.py
            guess = pd.Series(pipeline.guess_with_forest(X, missing, col, categorical), index=missing.index)
            if col not in categorical:
                guess = (guess + pipeline.guess_with_neighbors(X, missing, col, categorical)) / 2
            X[col] = X[col].fillna(guess.round() if col in pipeline.CONFIG["D07"]["integer"] else guess)
    return fillers


def export(slug):
    dataset, questions = CHECKS[slug]["id"], [q for _, step in CHECKS[slug]["steps"] for q in step]
    best = pd.read_csv(PROJECT / "results" / "best_models.csv").set_index("ID").loc[dataset, "model"]
    model = joblib.load(PROJECT / "saved_models" / dataset / f"{best}_tuned.joblib")["model"]
    model.set_params(**{key: 1 for key in model.get_params() if key.endswith("n_jobs")})    # one patient at a time

    folder = PROJECT / "data" / "prepared" / dataset
    X, y = pd.read_csv(folder / "X_train_imputed.csv"), pd.read_csv(folder / "y_train_imputed.csv").iloc[:, 0]
    if slug == "liver":                                      # for each answer: the typical patient with the other cancer
        known = X["Prev_known_cirrhosis"] == "y"
        reference = [typical(X[known & (y != answer)], questions) for answer in (0, 1)]
    else:
        reference = [typical(X if slug == "skin" else X[y == 0], questions)] * len(CHECKS[slug]["names"])

    joblib.dump({"model": model, "columns": list(X), "reference": reference,
                 "learned": {col: (X[col].min(), X[col].max()) for col, _, _, a in questions if isinstance(a, tuple)},
                 "fillers": liver_fillers({q[0] for q in questions} - {"Size"}) if slug == "liver" else []},
                MODELS / f"{slug}.joblib", compress=3)
    print(f"{slug}: {dataset}, {best}")


if __name__ == "__main__":
    MODELS.mkdir(exist_ok=True)
    for slug in CHECKS:
        export(slug)
