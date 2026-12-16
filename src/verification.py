"""Vérifications d'acceptation de la phase 5 TDSP."""
from __future__ import annotations

import json
import os

import numpy as np
import pandas as pd
from scipy.sparse import load_npz


COLONNES_RAPPORT = {
    "Raw Rows", "Original Rows", "Rows Removed By Cleaning", "Excluded Predictors",
    "Positive Class", "Duplicate Rows After Exclusions",
    "Test Rows With Identical Train Row", "Suspect Columns After Exclusions",
    "Info Notes", "Decision Status", "Decision Reasons", "Conflicting Predictor Profiles",
    "Rows In Conflicting Predictor Profiles",
}


def verifier_phase5(mode="sans_fuite", dossier_sortie=None):
    """Vérifie les artefacts complets et échoue si un contrôle ne passe pas.

    Écrit verification_report.csv, affiche le nombre de contrôles OK/ÉCHEC,
    puis retourne les contrôles si tous passent ou lève AssertionError sinon.
    """
    from src.preparation import (
        AVERTISSEMENTS, CIBLES, FUITE_PROBABLE, INFO_CHEVAUCHEMENT_D15,
        _dossier_mode,
    )

    if mode not in ("sans_fuite", "fidele_article"):
        raise ValueError("mode doit être 'sans_fuite' ou 'fidele_article'")
    root = os.fspath(dossier_sortie or _dossier_mode(mode))
    report_path = os.path.join(root, "preparation_report.csv")
    manifest_path = os.path.join(root, "preparation_manifest.csv")
    report = pd.read_csv(report_path, encoding="utf-8-sig")
    manifest = pd.read_csv(manifest_path, encoding="utf-8-sig")
    checks = []

    def check(name, ok, details=""):
        checks.append({"Contrôle": name, "Résultat": "OK" if bool(ok) else "ÉCHEC",
                       "Détail": str(details)})

    ids = set(CIBLES)
    check("16 lignes de rapport", len(report) == 16, len(report))
    check("16 lignes de manifeste", len(manifest) == 16, len(manifest))
    check("Rapport: 16 statuts Done", set(report.get("Status", [])) == {"Done"},
          report.get("Status", pd.Series(dtype=str)).value_counts().to_dict())
    check("Manifeste cohérent avec le rapport",
          set(report.get("Dataset ID", [])) == ids == set(manifest.get("Dataset ID", [])))
    check("Colonnes de rapport requises", COLONNES_RAPPORT.issubset(report.columns),
          ", ".join(sorted(COLONNES_RAPPORT - set(report.columns))))
    check("Mode homogène", set(report.get("Mode", [])) == {mode})

    if "Dataset ID" not in report.columns:
        raise AssertionError("Le rapport n'a pas de colonne Dataset ID")
    by_id = report.set_index("Dataset ID")
    scan_all_path = os.path.join(root, "leakage_scan_all.csv")
    if os.path.isfile(scan_all_path):
        scan_all = pd.read_csv(scan_all_path, encoding="utf-8-sig")
        check("Scan global couvre les 16 datasets", set(scan_all["Dataset ID"]) == ids)
    else:
        check("Scan global présent", False, scan_all_path)

    for dataset_id in sorted(ids, key=lambda value: int(value[1:])):
        prefix = f"{dataset_id}: "
        if dataset_id not in by_id.index:
            check(prefix + "rapport présent", False)
            continue
        row = by_id.loc[dataset_id]
        if str(row.get("Status", "")) != "Done":
            check(prefix + "statut Done", False, row.get("Status", "absent"))
            continue
        manual_open = bool(AVERTISSEMENTS[mode]["Décision ouverte"].get(dataset_id, ""))
        expected_review = (
            manual_open
            or str(row.get("Suspect Columns After Exclusions", "none")) != "none"
            or int(row.get("Test Rows With Identical Train Row", 0)) > 0
            or int(row.get("Smallest Class Rows", 0)) < 30
            or float(row.get("Imbalance Ratio Max/Min", 1.0)) >= 1.5
            or int(row.get("Conflicting Predictor Profiles", 0)) > 0
            or str(row.get("Positive Class", "")) == "AUTO (à confirmer)"
        )
        check(prefix + "Decision Status suit les règles",
              (str(row.get("Decision Status")) == "À revoir") == expected_review)
        folder = os.path.join(root, dataset_id)
        required_files = [
            "X_train_processed.npz", "X_test_processed.npz", "y_train.csv", "y_test.csv",
            "preprocessor.joblib", "feature_names.json", "target_mapping.json",
            "split_assignments.csv", "class_distribution.csv", "leakage_scan.csv",
        ]
        missing_files = [name for name in required_files if not os.path.isfile(os.path.join(folder, name))]
        check(prefix + "artefacts présents", not missing_files, ", ".join(missing_files))
        if missing_files:
            continue
        try:
            x_train = load_npz(os.path.join(folder, "X_train_processed.npz"))
            x_test = load_npz(os.path.join(folder, "X_test_processed.npz"))
            y_train = pd.read_csv(os.path.join(folder, "y_train.csv"), encoding="utf-8-sig").iloc[:, 0]
            y_test = pd.read_csv(os.path.join(folder, "y_test.csv"), encoding="utf-8-sig").iloc[:, 0]
            names = json.load(open(os.path.join(folder, "feature_names.json"), encoding="utf-8"))
            mapping = json.load(open(os.path.join(folder, "target_mapping.json"), encoding="utf-8"))
            assignments = pd.read_csv(os.path.join(folder, "split_assignments.csv"), encoding="utf-8-sig")
            scan = pd.read_csv(os.path.join(folder, "leakage_scan.csv"), encoding="utf-8-sig")
            check(prefix + "dimensions X/y align",
                  x_train.shape[0] == len(y_train) == int(row["Train Rows"]) and
                  x_test.shape[0] == len(y_test) == int(row["Test Rows"]) and
                  x_train.shape[1] == x_test.shape[1] == len(names) == int(row["Features After Encoding"]))
            check(prefix + "matrices finies", np.isfinite(x_train.data).all() and np.isfinite(x_test.data).all())
            check(prefix + "train + test = lignes étiquetées",
                  int(row["Train Rows"]) + int(row["Test Rows"]) == int(row["Rows With Target"]) and
                  len(assignments) == int(row["Rows With Target"]))
            check(prefix + "mapping de cible présent",
                  isinstance(mapping.get("source_to_encoded"), dict) and bool(mapping["source_to_encoded"]))
            check(prefix + "lignes brutes et retirées cohérentes",
                  int(row["Raw Rows"]) - int(row["Original Rows"]) == int(row["Rows Removed By Cleaning"]))

            if dataset_id in {f"D{i}" for i in range(1, 15)}:
                vals = set(y_train.dropna().unique()) | set(y_test.dropna().unique())
                check(prefix + "cible binaire 0/1", vals.issubset({0, 1}), sorted(vals))
            if dataset_id == "D2":
                check("D2: exactement deux classes", int(row["Classes"]) == 2)
            if dataset_id in {"D3", "D5", "D13", "D14"}:
                check(prefix + "classe positive AUTO explicitement signalée",
                      str(row["Positive Class"]) == "AUTO (à confirmer)")
            if dataset_id in {"D15", "D16"}:
                check(prefix + "cible multiclasses encodée", "LabelEncoder" in str(row["Positive Class"]))
            if dataset_id == "D12":
                id_result = scan.loc[scan["Colonne"] == "id"]
                id_detected = (len(id_result) == 1 and bool(id_result.iloc[0]["Suspecte"])
                               and float(id_result.iloc[0]["Score (balanced acc.)"]) >= 0.95)
                check("D12: id suspect dans le scan pré-exclusion", id_detected,
                      id_result["Score (balanced acc.)"].tolist())
                if mode == "sans_fuite":
                    check("D12 sans_fuite: 24 features, id exclu",
                          int(row["Features Before Encoding"]) == 24 and
                          "id" in str(row["Excluded Predictors"]) and
                          "numeric__id" not in names)
                    check("D12 sans_fuite: fuite signalée comme information",
                          "id exclu" in str(row.get("Info Notes", "")).lower() and
                          "id sépare" not in str(row["Decision Reasons"]).lower())
                else:
                    check("D12 fidèle: id conservé et marqué décision ouverte",
                          int(row["Features Before Encoding"]) == 25 and
                          str(row["Excluded Predictors"]) == "none" and
                          any(name.endswith("__id") for name in names) and
                          str(row["Decision Status"]) == "À revoir" and
                          "CONSERVÉ" in str(row["Decision Reasons"]).upper() and
                          "juger les modèles" in str(row["Decision Reasons"]).lower())
            if dataset_id == "D14":
                check("D14: index exclu et documenté",
                      "Unnamed: 0" in str(row["Excluded Predictors"]) and
                      "index fuyant" in str(row.get("Info Notes", "")).lower())
            if dataset_id == "D7":
                if mode == "sans_fuite":
                    expected = set(FUITE_PROBABLE["D7"]) & set(scan["Colonne"])
                    excluded = set(str(row["Excluded Predictors"]).split(", "))
                    check("D7 sans_fuite: colonnes suspectes retirées prudemment", expected.issubset(excluded), sorted(expected - excluded))
                    check("D7 sans_fuite: indicateurs de manquants générés",
                          any("missingindicator" in name.lower() for name in names))
                else:
                    check("D7 fidèle: hypothèses conservées", str(row["Excluded Predictors"]) == "none")
            if dataset_id == "D4":
                if mode == "sans_fuite":
                    check("D4 sans_fuite: time exclu faute de disponibilité confirmée",
                          "time" in str(row["Excluded Predictors"]).split(", "))
                else:
                    check("D4 fidèle: time conservé pour reproduction",
                          "time" not in str(row["Excluded Predictors"]).split(", "))
            if dataset_id in {"D8", "D10"}:
                if "profile_group_id" in assignments:
                    groups_train = set(assignments.loc[assignments["split"] == "train", "profile_group_id"])
                    groups_test = set(assignments.loc[assignments["split"] == "test", "profile_group_id"])
                    check(prefix + "profils répétés disjoints entre train/test",
                          groups_train.isdisjoint(groups_test))
                else:
                    check(prefix + "profil de split sauvegardé", False, "profile_group_id absent")
                if dataset_id == "D10":
                    check("D10: profils à labels contradictoires documentés",
                          int(row.get("Conflicting Predictor Profiles", 0)) == 19 and
                          int(row.get("Rows In Conflicting Predictor Profiles", 0)) == 38)
            if dataset_id == "D15":
                groups_train = set(assignments.loc[assignments["split"] == "train", "lesion_id"])
                groups_test = set(assignments.loc[assignments["split"] == "test", "lesion_id"])
                id_features = any("image_id" in name or "lesion_id" in name for name in names)
                check("D15: lésions disjointes", groups_train.isdisjoint(groups_test))
                check("D15: identifiants absents des features", not id_features)
                check("D15: exactement quatre predictors tabulaires",
                      int(row["Features Before Encoding"]) == 4)
                check("D15: scan sans identifiants",
                      not set(scan["Colonne"]) & {"image_id", "lesion_id"})
                check("D15: chevauchement tabulaire expliqué",
                      INFO_CHEVAUCHEMENT_D15 in str(row["Decision Reasons"]))
                check("D15: mapping 10 015 images complet",
                      len(assignments) == 10015 and assignments["image_path"].notna().all())
            if dataset_id == "D10":
                unlabeled_path = os.path.join(folder, "unlabeled_rows.csv")
                check("D10: ligne sans cible conservée", os.path.isfile(unlabeled_path) and
                      len(pd.read_csv(unlabeled_path, encoding="utf-8-sig")) == int(row["Rows Without Target"]))
        except Exception as exc:
            check(prefix + "lecture/contrôle des artefacts", False, f"{type(exc).__name__}: {exc}")

    checks_df = pd.DataFrame(checks)
    checks_df.to_csv(os.path.join(root, "verification_report.csv"), index=False, encoding="utf-8-sig")
    failed = checks_df[checks_df["Résultat"] == "ÉCHEC"]
    ok_count = int((checks_df["Résultat"] == "OK").sum())
    print(f"Vérification Phase 5 [{mode}] : {ok_count} OK / {len(failed)} ÉCHEC")
    if not failed.empty:
        for _, failure in failed.iterrows():
            print(f"ÉCHEC - {failure['Contrôle']}: {failure['Détail']}")
        raise AssertionError(f"{len(failed)} contrôle(s) de phase 5 ont échoué")
    return checks_df
