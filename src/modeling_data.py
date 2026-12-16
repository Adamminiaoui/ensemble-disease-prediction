"""Accès aux splits Phase 5 et construction de pipelines de modeling sans fuite."""
from __future__ import annotations

from sklearn.base import clone
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold
from sklearn.pipeline import Pipeline

from src.preparation import (
    charger_groupes_split,
    charger_split_brut,
    construire_preprocesseur,
)

DATASETS_GROUPES = {"D8", "D10", "D15"}


def charger_donnees_modeling(dataset_id, mode="sans_fuite", root=None):
    """Charge X/y bruts de train/test et les groupes CV lorsqu'ils existent.

    Les X ne sont pas prétraités. Le préprocesseur doit être dans le Pipeline
    passé à GridSearchCV/cross_validate pour être ajusté à l'intérieur de
    chaque fold. Pour D15, les modèles d'images doivent utiliser les chemins
    du manifeste et garder lesion_id comme groupe.
    """
    X_train, X_test, y_train, y_test = charger_split_brut(
        dataset_id, mode=mode, root=root
    )
    result = {
        "X_train": X_train,
        "X_test": X_test,
        "y_train": y_train,
        "y_test": y_test,
        "groups_train": None,
        "groups_test": None,
    }
    if dataset_id in DATASETS_GROUPES:
        result["groups_train"], result["groups_test"] = charger_groupes_split(
            dataset_id, mode=mode, root=root
        )
    return result


def construire_pipeline_modeling(dataset_id, X_train, estimateur):
    """Construit preprocessing + estimateur, sans ajuster sur les données.

    Ce Pipeline peut être fourni à GridSearchCV. Les médianes, modalités,
    indicateurs de manquants, catégories et échelles seront réappris dans
    chaque fold. D15 renvoie un pipeline tabulaire; le pipeline image doit
    être construit séparément.
    """
    preprocesseur, _, _ = construire_preprocesseur(X_train)
    return Pipeline([
        ("preprocessing", preprocesseur),
        ("model", clone(estimateur)),
    ])


def construire_cv_splitter(dataset_id, seed=42, n_splits=5):
    """Retourne une CV stratifiée ou groupée selon les contraintes du dataset."""
    if dataset_id in DATASETS_GROUPES:
        return StratifiedGroupKFold(
            n_splits=n_splits, shuffle=True, random_state=seed
        )
    return StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
