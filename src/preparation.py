"""Phase 5 TDSP pour les 16 datasets, avec contrôles contre la fuite."""
from __future__ import annotations

import json
import os

import joblib
import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import StratifiedGroupKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder, OneHotEncoder, StandardScaler

from src.acquisition import RACINE, charger, charger_inventaire
from src.leakage_scan import scanner_fuite

DOSSIER_NETTOYE = os.path.join(RACINE, "data", "cleaned")
DOSSIER_PROCESSED = os.path.join(RACINE, "data", "processed")
SEED = 42
TAILLE_TEST = 0.20

CIBLES = {
    "D1": "target", "D2": "num", "D3": "target", "D4": "death_event",
    "D5": "selector", "D6": "Selector", "D7": "Cancer", "D8": "class",
    "D9": "Outcome", "D10": "Diabetic", "D11": "Class",
    "D12": "classification", "D13": "Class", "D14": "target",
    "D15": "dx", "D16": "class",
}

# Exclusions conservatrices du mode sans_fuite: certaines sont des hypothèses
# de fuite temporelle/métier, d'autres sont très associées à la cible au scan.
# Les garder dans le dictionnaire ne signifie pas que leur fuite est confirmée.
COLONNES_A_EXCLURE = {"D12": ["id"], "D14": ["Unnamed: 0"]}

# À CONFIRMER par l'étudiante: hypothèses basées sur les noms des colonnes,
# à vérifier avec le protocole et la temporalité clinique de D7.
FUITE_PROBABLE = {
    "D7": [
        "HCC_TNM_Stage", "HCC_BCLC_Stage", "ICC_TNM_Stage", "Treatment_grps",
        "Survival_fromMDM", "Alive_Dead", "Time_diagnosis_1st_Tx",
        "Time_MDM_1st_treatment", "Time_decisiontotreat_1st_treatment",
        # Exclusions conservatrices en mode sans_fuite: ces colonnes sont
        # également signalées par le scan univarié, en attente d'une revue métier.
        "Bleed", "Etiology", "Cirrhosis", "Surveillance_programme",
    ]
}

# D4: durée de suivi potentiellement indisponible au moment de prédiction.
RISQUE_TEMPORAL = {"D4": ["time"]}

# Images/lesions sont des clés techniques pour D15, jamais des predictors.
IDENTIFIANTS_A_EXCLURE = {"D15": ["image_id", "lesion_id"]}
GROUPE = {"D15": "lesion_id"}

# Valeur de la classe positive dans les fichiers cleaned. Les autres classes
# sont négatives pour ces tâches binaires; aucune valeur n'est devinée.
CLASSE_POSITIVE = {
    "D1": 1, "D4": 1, "D6": 1, "D7": "Y", "D8": "Positive",
    "D9": 1, "D10": "yes", "D11": 1, "D12": "ckd",
}

AVERTISSEMENTS = {
    "sans_fuite": {
        "Décision ouverte": {
            "D1": "Doublons supprimés; provenance et hypothèse des zéros impossibles à confirmer.",
            "D3": "Suppression massive des doublons et codes de manquants à confirmer avec la source.",
            "D4": "time (durée de suivi) est exclue en mode sans_fuite car sa disponibilité au moment de prédiction n'est pas confirmée; valider cette hypothèse.",
            "D5": "selector est un marqueur de découpage, pas un diagnostic; drinks reste un prédicteur et la cible est à confirmer.",
            "D7": "Variables à forte association exclues prudemment en mode sans_fuite; confirmer leur disponibilité et leur rôle avec la source.",
            "D8": "Profils identiques conservés; des doublons identiques peuvent traverser le split.",
            "D9": "Interprétation des zéros impossibles comme valeurs manquantes à confirmer.",
            "D10": "Une ligne sans cible est conservée hors split supervisé; incohérences des données à revoir.",
            "D15": "dx_type peut être un proxy de dx; vérifier son rôle dans le protocole.",
        },
        "Information": {
            "D2": "Cible recodée en binaire (0 sain, 1-4 malade) pour comparaison avec l'article.",
            "D12": "id exclu des predictors en mode sans_fuite; la fuite connue est traitée.",
            "D14": "Unnamed: 0 exclue des predictors; l'index fuyant est traité.",
        },
    },
    "fidele_article": {
        "Décision ouverte": {
            "D1": "Doublons supprimés; provenance et hypothèse des zéros impossibles à confirmer.",
            "D3": "Suppression massive des doublons et codes de manquants à confirmer avec la source.",
            "D4": "time (durée de suivi) est conservée pour la reproduction fidèle; confirmer si elle est disponible au moment de prédiction avant toute interprétation.",
            "D5": "selector est un marqueur de découpage, pas un diagnostic; drinks reste un prédicteur et la cible est à confirmer.",
            "D7": "Variables suspectes conservées pour comparaison; hypothèses à confirmer. Ne pas interpréter les scores avant revue.",
            "D8": "Profils identiques conservés; des doublons identiques peuvent traverser le split.",
            "D9": "Interprétation des zéros impossibles comme valeurs manquantes à confirmer.",
            "D10": "Une ligne sans cible est conservée hors split supervisé; incohérences des données à revoir.",
            "D12": "id est CONSERVÉ. Il sépare les classes (ckd/notckd): fuite connue, à ne pas utiliser pour juger les modèles.",
            "D15": "dx_type peut être un proxy de dx; vérifier son rôle dans le protocole.",
        },
        "Information": {
            "D2": "Cible recodée en binaire (0 sain, 1-4 malade) pour comparaison avec l'article.",
            "D14": "Unnamed: 0 exclue des predictors; l'index fuyant est traité.",
        },
    },
}

INFO_CHEVAUCHEMENT_D15 = (
    "Chevauchement de profils tabulaires attendu (4 variables) ; pas une fuite de lésion"
)


def _messages_avertissement(dataset_id: str, mode: str) -> tuple[str, str]:
    if mode not in AVERTISSEMENTS:
        raise ValueError(f"Mode d'avertissement inconnu: {mode}")
    par_mode = AVERTISSEMENTS[mode]
    return (par_mode["Décision ouverte"].get(dataset_id, ""),
            par_mode["Information"].get(dataset_id, ""))


def _dossier_mode(mode: str) -> str:
    if mode not in ("sans_fuite", "fidele_article"):
        raise ValueError("mode doit être 'sans_fuite' ou 'fidele_article'")
    nom = "phase5" if mode == "sans_fuite" else "phase5_article"
    return os.path.join(DOSSIER_PROCESSED, nom)


def _colonnes_exclues(dataset_id: str, mode: str, columns) -> list[str]:
    if mode == "sans_fuite":
        exclure = list(COLONNES_A_EXCLURE.get(dataset_id, []))
        exclure += FUITE_PROBABLE.get(dataset_id, [])
    elif mode == "fidele_article":
        # Pour la reproduction, ne retirer que l'index de ligne D14.
        exclure = ["Unnamed: 0"] if dataset_id == "D14" else []
    else:
        raise ValueError("mode doit être 'sans_fuite' ou 'fidele_article'")
    exclure += IDENTIFIANTS_A_EXCLURE.get(dataset_id, [])
    return [c for c in dict.fromkeys(exclure) if c in columns]


def _recoder_cible(dataset_id: str, y_original: pd.Series):
    """Encode y et retourne mapping d'origine -> entier et classe positive."""
    present = y_original.notna()
    # object évite que pandas StringDtype refuse l'affectation des codes int.
    y = y_original.astype("object").copy()
    classes = list(pd.unique(y_original[present]))
    if dataset_id == "D2":
        numeric = pd.to_numeric(y_original[present], errors="raise")
        y.loc[present] = (numeric > 0).astype(int).to_numpy()
        mapping = {str(v): int(float(v) > 0) for v in sorted(classes, key=lambda v: float(v))}
        return y.astype("Int64"), mapping, "1 (valeurs source num 1-4 = malade)"

    if dataset_id in CLASSE_POSITIVE:
        positive = CLASSE_POSITIVE[dataset_id]
        if len(classes) != 2:
            raise ValueError(f"{dataset_id}: cible attendue binaire, classes observées={classes}")
        if positive not in classes:
            raise ValueError(f"{dataset_id}: classe positive {positive!r} absente des classes {classes}")
        y.loc[present] = (y_original[present] == positive).astype(int).to_numpy()
        mapping = {str(v): int(v == positive) for v in classes}
        return y.astype("Int64"), mapping, str(positive)

    # Les multiclasses D15/D16 et les binaires sans classe déclarée passent
    # par LabelEncoder; AUTO reste affiché pour toute cible binaire implicite.
    encoder = LabelEncoder()
    coded = encoder.fit_transform(y_original[present])
    y.loc[present] = coded
    mapping = {str(label): int(code) for code, label in enumerate(encoder.classes_)}
    if dataset_id in ("D15", "D16"):
        positive_label = "Multiclass (LabelEncoder)"
    else:
        if len(encoder.classes_) != 2:
            raise ValueError(f"{dataset_id}: cible sans définition positive et non binaire")
        positive_label = "AUTO (à confirmer)"
    return y.astype("Int64"), mapping, positive_label


def construire_preprocesseur(X_train: pd.DataFrame):
    """Construit un ColumnTransformer non ajusté pour l'usage dans Pipeline/CV."""
    numeriques = list(X_train.select_dtypes(include=["number", "bool"]).columns)
    categorielles = [c for c in X_train.columns if c not in numeriques]
    num_vides = [c for c in numeriques if X_train[c].isna().all()]
    cat_vides = [c for c in categorielles if X_train[c].isna().all()]
    num_nonvides = [c for c in numeriques if c not in num_vides]
    cat_nonvides = [c for c in categorielles if c not in cat_vides]
    transformers = []
    if num_nonvides:
        transformers.append(("numeric", Pipeline([
            ("imputer", SimpleImputer(strategy="median", keep_empty_features=True,
                                       add_indicator=True)),
            ("scaler", StandardScaler()),
        ]), num_nonvides))
    if num_vides:
        transformers.append(("numeric_empty", Pipeline([
            ("imputer", SimpleImputer(strategy="constant", fill_value=0,
                                       keep_empty_features=True, add_indicator=True)),
            ("scaler", StandardScaler()),
        ]), num_vides))
    if cat_nonvides:
        transformers.append(("categorical", Pipeline([
            ("imputer", SimpleImputer(strategy="most_frequent", keep_empty_features=True,
                                       add_indicator=True)),
            ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=True)),
        ]), cat_nonvides))
    if cat_vides:
        transformers.append(("categorical_empty", Pipeline([
            ("imputer", SimpleImputer(strategy="constant", fill_value="__ALL_MISSING__",
                                       keep_empty_features=True, add_indicator=True)),
            ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=True)),
        ]), cat_vides))
    if not transformers:
        raise ValueError("Aucune variable explicative disponible")
    return ColumnTransformer(transformers, remainder="drop", sparse_threshold=1.0,
                             verbose_feature_names_out=True), numeriques, categorielles


def _ham_image_index():
    racine = os.path.join(RACINE, "data", "raw", "D15_ham10000")
    index = {}
    for sous_dossier in ("HAM10000_images_part_1", "HAM10000_images_part_2"):
        dossier = os.path.join(racine, sous_dossier)
        if os.path.isdir(dossier):
            for nom in os.listdir(dossier):
                if nom.lower().endswith((".jpg", ".jpeg", ".png")):
                    cle = os.path.splitext(nom)[0]
                    if cle in index:
                        raise ValueError(f"Image en double: {cle}")
                    index[cle] = os.path.relpath(os.path.join(dossier, nom), RACINE)
    return index


def _split_indices(dataset_id, X, y, groups=None):
    indices = np.arange(len(y))
    if dataset_id in ("D8", "D10", "D15"):
        if groups is None or pd.Series(groups).isna().any():
            raise ValueError(f"{dataset_id} exige des groupes non manquants")
        splitter = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)
        y_array = np.asarray(y)
        full_props = pd.Series(y_array).value_counts(normalize=True).sort_index()
        candidates = []
        for train_idx, test_idx in splitter.split(X, y_array, groups):
            if len(set(y_array[train_idx])) < len(full_props) or len(set(y_array[test_idx])) < len(full_props):
                continue
            test_props = pd.Series(y_array[test_idx]).value_counts(normalize=True).reindex(
                full_props.index, fill_value=0
            )
            score = abs(len(test_idx) / len(y_array) - TAILLE_TEST) + float(
                (test_props - full_props).abs().sum()
            )
            candidates.append((score, train_idx, test_idx))
        if not candidates:
            raise ValueError(f"{dataset_id}: aucun split groupé ne conserve toutes les classes")
        _, train_idx, test_idx = min(candidates, key=lambda item: item[0])
        if set(np.asarray(groups)[train_idx]) & set(np.asarray(groups)[test_idx]):
            raise AssertionError(f"Groupes train/test chevauchants pour {dataset_id}")
        group_name = "lesion_id" if dataset_id == "D15" else "profil_predicteurs"
        return train_idx, test_idx, f"StratifiedGroupKFold(5), groupe={group_name}"
    train_idx, test_idx = train_test_split(
        indices, test_size=TAILLE_TEST, random_state=SEED, stratify=np.asarray(y)
    )
    return train_idx, test_idx, "train_test_split(stratifie)"


def _counts(y, split_name, dataset_id):
    counts = pd.Series(y).value_counts(dropna=False)
    return [{"Dataset ID": dataset_id, "Split": split_name,
             "Class": str(label), "Count": int(n)} for label, n in counts.items()]


def _prepare_one(dataset_id, df, raw_rows, mode, out_dir):
    target = CIBLES[dataset_id]
    if target not in df:
        raise ValueError(f"Cible absente: {target}")
    y_original = df[target].copy()
    y_encoded, mapping, positive_class = _recoder_cible(dataset_id, y_original)
    labeled = y_original.notna().to_numpy()
    valid_rows = np.flatnonzero(labeled)
    if dataset_id in GROUPE:
        groups_all = df[GROUPE[dataset_id]].copy()
    elif dataset_id in ("D8", "D10"):
        predictors_for_groups = df.drop(columns=[target]).astype("string").fillna("__NA__")
        groups_all = pd.util.hash_pandas_object(
            predictors_for_groups, index=False
        ).astype("uint64")
    else:
        groups_all = None

    # Le scan précède les exclusions explicites, afin de montrer les colonnes
    # retirées. Pour D15 les clés d'image/lesion ne sont jamais scorées.
    ids_to_hide = IDENTIFIANTS_A_EXCLURE.get(dataset_id, [])
    X_for_scan = df.drop(columns=[target] + [c for c in ids_to_hide if c in df.columns]).copy()
    X_labeled_scan = X_for_scan.iloc[valid_rows].reset_index(drop=True)
    y_labeled = y_encoded.iloc[valid_rows].astype(int).reset_index(drop=True)
    scan = scanner_fuite(X_labeled_scan, y_labeled, seed=SEED)
    scan_path = os.path.join(out_dir, "leakage_scan.csv")
    scan.to_csv(scan_path, index=False, encoding="utf-8-sig")

    excluded = _colonnes_exclues(dataset_id, mode, df.columns)
    if mode == "sans_fuite":
        excluded += [c for c in RISQUE_TEMPORAL.get(dataset_id, []) if c in df.columns]
        excluded = list(dict.fromkeys(excluded))
    X_all = df.drop(columns=[target] + excluded).copy()
    duplicate_rows = int(X_all.duplicated().sum())
    X = X_all.iloc[valid_rows].reset_index(drop=True)
    y = y_encoded.iloc[valid_rows].astype(int).reset_index(drop=True)
    groups = groups_all.iloc[valid_rows].reset_index(drop=True) if groups_all is not None else None
    if y.nunique() < 2 or y.value_counts().min() < 2:
        raise ValueError("La cible ne permet pas un split stratifié avec au moins deux classes")

    train_idx, test_idx, split_method = _split_indices(dataset_id, X, y, groups)
    X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
    y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]
    test_rows_with_identical_train = int(
        len(X_test.merge(X_train.drop_duplicates(), how="inner"))
    )

    prep, num_cols, cat_cols = construire_preprocesseur(X_train)
    # Seul X_train apprend les médianes, modes, catégories et échelles.
    X_train_t = sparse.csr_matrix(prep.fit_transform(X_train))
    X_test_t = sparse.csr_matrix(prep.transform(X_test))
    if not np.isfinite(X_train_t.data).all() or not np.isfinite(X_test_t.data).all():
        raise AssertionError("NaN/Inf reste dans les matrices transformées")

    sparse.save_npz(os.path.join(out_dir, "X_train_processed.npz"), X_train_t)
    sparse.save_npz(os.path.join(out_dir, "X_test_processed.npz"), X_test_t)
    pd.DataFrame({target: y_train}).to_csv(os.path.join(out_dir, "y_train.csv"), index=False, encoding="utf-8-sig")
    pd.DataFrame({target: y_test}).to_csv(os.path.join(out_dir, "y_test.csv"), index=False, encoding="utf-8-sig")
    joblib.dump(prep, os.path.join(out_dir, "preprocessor.joblib"))
    feature_names = [str(v) for v in prep.get_feature_names_out()]
    with open(os.path.join(out_dir, "feature_names.json"), "w", encoding="utf-8") as f:
        json.dump(feature_names, f, ensure_ascii=False, indent=2)
    with open(os.path.join(out_dir, "target_mapping.json"), "w", encoding="utf-8") as f:
        json.dump({"source_to_encoded": mapping, "positive_class": positive_class},
                  f, ensure_ascii=False, indent=2)

    split_names = np.full(len(y), "unassigned", dtype=object)
    split_names[train_idx] = "train"
    split_names[test_idx] = "test"
    split_order = np.full(len(y), -1, dtype=int)
    split_order[train_idx] = np.arange(len(train_idx))
    split_order[test_idx] = np.arange(len(test_idx))
    assignment = pd.DataFrame({
        "source_row_id": valid_rows,
        "split": split_names,
        "split_order": split_order,
        target: y.to_numpy(),
        "target_original": y_original.iloc[valid_rows].to_numpy(),
    })
    if groups is not None:
        if dataset_id in GROUPE:
            assignment[GROUPE[dataset_id]] = groups.to_numpy()
        else:
            assignment["profile_group_id"] = groups.to_numpy()
    if dataset_id == "D15":
        image_index = _ham_image_index()
        image_ids = df.iloc[valid_rows]["image_id"].astype(str).tolist()
        missing = [v for v in image_ids if v not in image_index]
        if missing:
            raise FileNotFoundError(f"{len(missing)} images manquantes, exemple: {missing[:3]}")
        assignment["image_id"] = image_ids
        assignment["image_path"] = [image_index[v] for v in image_ids]
    assignment.to_csv(os.path.join(out_dir, "split_assignments.csv"), index=False, encoding="utf-8-sig")

    if len(unlabeled := np.flatnonzero(~labeled)):
        df.iloc[unlabeled].assign(_source_row_id=unlabeled).to_csv(
            os.path.join(out_dir, "unlabeled_rows.csv"), index=False, encoding="utf-8-sig")

    class_counts = _counts(y, "all", dataset_id) + _counts(y_train, "train", dataset_id) + _counts(y_test, "test", dataset_id)
    pd.DataFrame(class_counts).to_csv(os.path.join(out_dir, "class_distribution.csv"), index=False, encoding="utf-8-sig")
    suspect_set = set(scan.loc[scan["Suspecte"], "Colonne"])
    suspects_after = [c for c in X.columns if c in suspect_set]
    smallest_class = int(y.value_counts().min())
    class_counts_all = y.value_counts()
    imbalance_ratio = float(class_counts_all.max() / class_counts_all.min())

    decision_open, info_note = _messages_avertissement(dataset_id, mode)
    reasons = [decision_open] if decision_open else []
    decision_required = bool(decision_open)
    if imbalance_ratio >= 1.5:
        reasons.append(
            "Déséquilibre des classes (ratio max/min >= 1.5): stratégie d'évaluation à documenter"
        )
        decision_required = True
    conflicting_groups = 0
    rows_in_conflicting_groups = 0
    if dataset_id in ("D8", "D10"):
        targets_by_group = pd.DataFrame({"group": groups.to_numpy(), "target": y.to_numpy()})
        targets_by_group = targets_by_group.groupby("group")["target"].nunique()
        conflicting_ids = targets_by_group[targets_by_group > 1].index
        conflicting_groups = int(len(conflicting_ids))
        rows_in_conflicting_groups = int(pd.Series(groups.to_numpy()).isin(conflicting_ids).sum())
        if conflicting_groups:
            reasons.append(
                f"{conflicting_groups} profils prédicteurs répétés ont des cibles contradictoires "
                f"({rows_in_conflicting_groups} lignes); revue des labels requise"
            )
            decision_required = True
    if dataset_id == "D15":
        reasons.append(INFO_CHEVAUCHEMENT_D15)
    if suspects_after:
        reasons.append("Colonnes suspectes après exclusions: " + ", ".join(suspects_after))
        decision_required = True
    if test_rows_with_identical_train > 0:
        reasons.append(f"{test_rows_with_identical_train} lignes test identiques à une ligne train")
        decision_required = True
    if smallest_class < 30:
        reasons.append(f"Plus petite classe = {smallest_class} (<30)")
        decision_required = True
    if positive_class == "AUTO (à confirmer)":
        reasons.append("Classe positive déterminée automatiquement, à confirmer")
        decision_required = True

    return {
        "Dataset ID": dataset_id,
        "Raw Rows": int(raw_rows),
        "Original Rows": int(len(df)),
        "Rows Removed By Cleaning": int(raw_rows - len(df)),
        "Rows With Target": int(len(y)),
        "Rows Without Target": int(len(unlabeled)),
        "Train Rows": int(len(train_idx)),
        "Test Rows": int(len(test_idx)),
        "Target": target,
        "Positive Class": positive_class,
        "Classes": int(y.nunique()),
        "Class Counts": " | ".join(f"{k}:{v}" for k, v in class_counts_all.items()),
        "Features Before Encoding": int(X.shape[1]),
        "Features After Encoding": int(X_train_t.shape[1]),
        "Numeric Features": len(num_cols),
        "Categorical Features": len(cat_cols),
        "Duplicate Rows After Exclusions": duplicate_rows,
        "Test Rows With Identical Train Row": test_rows_with_identical_train,
        "Excluded Predictors": ", ".join(excluded) or "none",
        "Suspect Columns After Exclusions": ", ".join(suspects_after) or "none",
        "Imbalance Ratio Max/Min": round(imbalance_ratio, 3),
        "Imbalance Review": "review (no automatic resampling)" if imbalance_ratio >= 1.5 else "no marked imbalance",
        "Smallest Class Rows": smallest_class,
        "Split Method": split_method,
        "Conflicting Predictor Profiles": conflicting_groups,
        "Rows In Conflicting Predictor Profiles": rows_in_conflicting_groups,
        "Decision Status": "À revoir" if decision_required else "OK",
        "Decision Reasons": " | ".join(reasons) or "Aucune décision en suspens détectée.",
        "Info Notes": info_note,
        "Status": "Done",
        "Output Directory": os.path.relpath(out_dir, RACINE),
    }


def lancer_preparation(mode="sans_fuite", dossier_nettoye=DOSSIER_NETTOYE, dossier_sortie=None):
    """Exécute la phase 5; choisit le dossier de sortie selon le mode demandé."""
    if mode not in ("sans_fuite", "fidele_article"):
        raise ValueError("mode doit être 'sans_fuite' ou 'fidele_article'")
    root = dossier_sortie or _dossier_mode(mode)
    os.makedirs(root, exist_ok=True)
    inventory = charger_inventaire()
    report, manifest, scans = [], [], []
    for _, meta in inventory.iterrows():
        dataset_id = str(meta["Dataset ID"])
        source = os.path.join(dossier_nettoye, f"{dataset_id}_cleaned.csv")
        out_dir = os.path.join(root, dataset_id)
        os.makedirs(out_dir, exist_ok=True)
        try:
            df = pd.read_csv(source)
            raw_rows = len(charger(dataset_id))
            row = _prepare_one(dataset_id, df, raw_rows, mode, out_dir)
            row["Dataset Name"] = meta["Dataset Name"]
            row["Mode"] = mode
            report.append(row)
            manifest.append({
                "Dataset ID": dataset_id,
                "Dataset Name": meta["Dataset Name"],
                "Disease Category": meta["Disease Category"],
                "Target": CIBLES[dataset_id],
                "Mode": mode,
                "Rows Train": row["Train Rows"],
                "Rows Test": row["Test Rows"],
                "Output Directory": row["Output Directory"],
                "Status": "Done",
            })
            scan_df = pd.read_csv(os.path.join(out_dir, "leakage_scan.csv"))
            scan_df.insert(0, "Dataset ID", dataset_id)
            scan_df.insert(1, "Mode", mode)
            scans.append(scan_df)
        except Exception as exc:
            decision_open, info_note = _messages_avertissement(dataset_id, mode)
            report.append({"Dataset ID": dataset_id, "Dataset Name": meta["Dataset Name"],
                           "Mode": mode, "Status": f"Error: {type(exc).__name__}: {str(exc)[:300]}",
                           "Decision Status": "À revoir", "Decision Reasons": str(exc)[:300],
                           "Info Notes": info_note})

    report_df = pd.DataFrame(report)
    manifest_df = pd.DataFrame(manifest)
    report_df.to_csv(os.path.join(root, "preparation_report.csv"), index=False, encoding="utf-8-sig")
    manifest_df.to_csv(os.path.join(root, "preparation_manifest.csv"), index=False, encoding="utf-8-sig")
    if scans:
        pd.concat(scans, ignore_index=True).to_csv(
            os.path.join(root, "leakage_scan_all.csv"), index=False, encoding="utf-8-sig")
    from src.verification import verifier_phase5
    verifier_phase5(mode=mode, dossier_sortie=root)
    return report_df


def charger_split_brut(dataset_id, mode="sans_fuite", root=None):
    """Reconstruit X_train, X_test, y_train, y_test avant transformation.

    Pour GridSearchCV, créer ensuite un Pipeline avec le préprocesseur retourné
    par construire_preprocesseur(X_train)[0] et l'estimateur à évaluer. Pour
    D15, lire lesion_id dans split_assignments.csv (aligné via source_row_id)
    et fournir ces groupes à une CV groupée pour éviter une fuite de lésion.
    """
    if dataset_id not in CIBLES:
        raise KeyError(f"Dataset inconnu: {dataset_id}")
    if mode not in ("sans_fuite", "fidele_article"):
        raise ValueError("mode doit être 'sans_fuite' ou 'fidele_article'")
    root = root or _dossier_mode(mode)
    folder = os.path.join(root, dataset_id)
    assignments = pd.read_csv(os.path.join(folder, "split_assignments.csv"))
    df = pd.read_csv(os.path.join(DOSSIER_NETTOYE, f"{dataset_id}_cleaned.csv"))
    target = CIBLES[dataset_id]
    excluded = _colonnes_exclues(dataset_id, mode, df.columns)
    X_all = df.drop(columns=[target] + excluded)
    y_all, _, _ = _recoder_cible(dataset_id, df[target])
    train_ids = assignments.loc[assignments["split"] == "train"].sort_values("split_order")["source_row_id"].astype(int).to_numpy()
    test_ids = assignments.loc[assignments["split"] == "test"].sort_values("split_order")["source_row_id"].astype(int).to_numpy()
    return (
        X_all.iloc[train_ids].reset_index(drop=True),
        X_all.iloc[test_ids].reset_index(drop=True),
        y_all.iloc[train_ids].astype(int).reset_index(drop=True),
        y_all.iloc[test_ids].astype(int).reset_index(drop=True),
    )


def charger_groupes_split(dataset_id, mode="sans_fuite", root=None):
    """Retourne les groupes alignés sur X_train/X_test pour la validation croisée.

    D8/D10: profils prédicteurs répétés; D15: lesion_id. Les groupes sont
    ordonnés selon split_order, exactement comme charger_split_brut.
    """
    if dataset_id not in ("D8", "D10", "D15"):
        raise ValueError(f"{dataset_id} n'a pas de groupe de split configuré")
    if mode not in ("sans_fuite", "fidele_article"):
        raise ValueError("mode doit être 'sans_fuite' ou 'fidele_article'")
    folder = os.path.join(os.fspath(root or _dossier_mode(mode)), dataset_id)
    assignments = pd.read_csv(os.path.join(folder, "split_assignments.csv"))
    group_col = "lesion_id" if dataset_id == "D15" else "profile_group_id"
    if group_col not in assignments:
        raise FileNotFoundError(f"Colonne de groupe absente: {group_col}")
    train = assignments.loc[assignments["split"] == "train"].sort_values("split_order")
    test = assignments.loc[assignments["split"] == "test"].sort_values("split_order")
    return train[group_col].reset_index(drop=True), test[group_col].reset_index(drop=True)


def iterer_lots_images(split_assignments, split="train", batch_size=32, size=(224, 224)):
    """Charge D15 par lots, RGB float32 [0,1]; size reste configurable."""
    from PIL import Image

    manifest = pd.read_csv(split_assignments)
    subset = manifest[manifest["split"] == split]
    ids, xs, ys = [], [], []
    for _, row in subset.iterrows():
        path = os.path.join(RACINE, str(row["image_path"]))
        with Image.open(path) as im:
            xs.append(np.asarray(im.convert("RGB").resize(size, Image.Resampling.BILINEAR), dtype=np.float32) / 255.0)
        ids.append(row["image_id"])
        ys.append(int(row[CIBLES["D15"]]))
        if len(xs) == batch_size:
            yield ids, np.stack(xs), np.asarray(ys, dtype=np.int64)
            ids, xs, ys = [], [], []
    if xs:
        yield ids, np.stack(xs), np.asarray(ys, dtype=np.int64)
