"""Diagnostic univarié des colonnes potentiellement fuyantes."""
from __future__ import annotations

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.tree import DecisionTreeClassifier


def scanner_fuite(X: pd.DataFrame, y, seuil: float = 0.95, seed: int = 42) -> pd.DataFrame:
    """Score chaque colonne seule en CV; garde les NaN comme signal possible.

    Ce scanner est un outil de diagnostic et n'entraîne aucun modèle de production.
    Il ne sait pas respecter les groupes de D15: ses scores y sont informatifs.
    """
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    lignes = []
    for col in X.columns:
        valeurs = X[[col]].copy()
        if pd.api.types.is_numeric_dtype(X[col]):
            prep = ColumnTransformer([
                ("c", SimpleImputer(strategy="constant", fill_value=-999999), [col])
            ])
        else:
            prep = ColumnTransformer([("c", Pipeline([
                ("i", SimpleImputer(strategy="constant", fill_value="__NA__")),
                ("o", OneHotEncoder(handle_unknown="ignore")),
            ]), [col])])
        modele = Pipeline([
            ("p", prep),
            ("t", DecisionTreeClassifier(max_depth=3, random_state=seed)),
        ])
        score = cross_val_score(modele, valeurs, y, cv=cv, scoring="balanced_accuracy").mean()
        lignes.append({
            "Colonne": col,
            "Score (balanced acc.)": round(float(score), 3),
            "% manquants": round(float(X[col].isna().mean() * 100), 1),
            "Suspecte": bool(score >= seuil),
        })
    return pd.DataFrame(lignes).sort_values(
        "Score (balanced acc.)", ascending=False, ignore_index=True
    )
