"""Generate a detailed, reproducible French PDF report for the TDSP pipeline."""
from __future__ import annotations

import os
from xml.sax.saxutils import escape

import pandas as pd
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import A4, landscape
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import mm
from reportlab.platypus import (
    SimpleDocTemplate, Paragraph, Spacer, PageBreak, Table, TableStyle,
    KeepTogether,
)

from src.acquisition import RACINE

OUT = os.path.join(RACINE, "output", "pdf", "rapport_pipeline_tdsp.pdf")
INVENTORY = os.path.join(RACINE, "reports", "dataset_inventory.csv")
CLEANING = os.path.join(RACINE, "reports", "cleaning_report.csv")
PREP = os.path.join(RACINE, "data", "processed", "phase5", "preparation_report.csv")

NAVY = colors.HexColor("#16324F")
TEAL = colors.HexColor("#087E8B")
PALE = colors.HexColor("#EAF2F5")
GRAY = colors.HexColor("#52606D")


def ptext(value, maxlen=2500):
    if pd.isna(value):
        return ""
    value = str(value).replace("\u2011", "-").replace("\u2013", "-").replace("\u2014", "-")
    return escape(value[:maxlen]).replace("\n", "<br/>")


def make_styles():
    s = getSampleStyleSheet()
    s.add(ParagraphStyle(name="CoverTitle", parent=s["Title"], fontName="Helvetica-Bold",
                         fontSize=25, leading=31, textColor=NAVY, alignment=TA_CENTER, spaceAfter=12))
    s.add(ParagraphStyle(name="Sub", parent=s["Normal"], fontSize=11, leading=16,
                         textColor=GRAY, alignment=TA_CENTER))
    s.add(ParagraphStyle(name="H1x", parent=s["Heading1"], fontName="Helvetica-Bold",
                         fontSize=17, leading=21, textColor=NAVY, spaceBefore=5, spaceAfter=9))
    s.add(ParagraphStyle(name="H2x", parent=s["Heading2"], fontName="Helvetica-Bold",
                         fontSize=11.5, leading=14, textColor=TEAL, spaceBefore=7, spaceAfter=4))
    s.add(ParagraphStyle(name="Bodyx", parent=s["BodyText"], fontSize=9, leading=13,
                         spaceAfter=6, textColor=colors.HexColor("#263238")))
    s.add(ParagraphStyle(name="Smallx", parent=s["BodyText"], fontSize=7.2, leading=9,
                         textColor=colors.HexColor("#263238")))
    s.add(ParagraphStyle(name="Tinyx", parent=s["BodyText"], fontSize=6.5, leading=8,
                         textColor=colors.HexColor("#263238")))
    s.add(ParagraphStyle(name="TinyHead", parent=s["BodyText"], fontName="Helvetica-Bold",
                         fontSize=6.5, leading=8, textColor=colors.white))
    return s


def table(data, widths, font=8, repeat=1, header=True):
    t = Table(data, colWidths=widths, repeatRows=repeat if header else 0, hAlign="LEFT")
    commands = [
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("LEFTPADDING", (0, 0), (-1, -1), 5), ("RIGHTPADDING", (0, 0), (-1, -1), 5),
        ("TOPPADDING", (0, 0), (-1, -1), 4), ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
        ("GRID", (0, 0), (-1, -1), .35, colors.HexColor("#CFD8DC")),
        ("FONTSIZE", (0, 0), (-1, -1), font),
    ]
    if header:
        commands += [("BACKGROUND", (0, 0), (-1, 0), NAVY),
                     ("TEXTCOLOR", (0, 0), (-1, 0), colors.white)]
    for r in range(1 if header else 0, len(data)):
        if r % 2 == 0:
            commands.append(("BACKGROUND", (0, r), (-1, r), PALE))
    t.setStyle(TableStyle(commands))
    return t


def footer(canvas, doc):
    canvas.saveState()
    w, _ = doc.pagesize
    canvas.setStrokeColor(colors.HexColor("#D6E0E5"))
    canvas.line(18 * mm, 14 * mm, w - 18 * mm, 14 * mm)
    canvas.setFont("Helvetica", 7.5)
    canvas.setFillColor(GRAY)
    canvas.drawString(18 * mm, 9 * mm, "Projet maladies chroniques | Pipeline TDSP | Document de travail")
    canvas.drawRightString(w - 18 * mm, 9 * mm, f"Page {doc.page}")
    canvas.restoreState()


def build():
    inv = pd.read_csv(INVENTORY).fillna("")
    clean = pd.read_csv(CLEANING).fillna("")
    prep = pd.read_csv(PREP).fillna("")
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    styles = make_styles()
    story = []
    body = lambda x: Paragraph(x, styles["Bodyx"])
    h1 = lambda x: Paragraph(x, styles["H1x"])
    h2 = lambda x: Paragraph(x, styles["H2x"])

    story += [Spacer(1, 32 * mm), Paragraph("PIPELINE DE PRÉPARATION DES DONNÉES", styles["CoverTitle"]),
              Paragraph("Démarche TDSP - Inventaire, compréhension, nettoyage et préparation", styles["Sub"]),
              Spacer(1, 12 * mm),
              body("Rapport technique détaillé du pipeline réalisé dans le projet de prédiction des maladies chroniques. Il décrit les traitements effectivement présents, leurs contrôles, leurs limites et les décisions à valider avant toute modélisation."),
              Spacer(1, 6 * mm),
              table([[Paragraph("Périmètre", styles["Smallx"]), Paragraph("État observé", styles["Smallx"])],
                     [Paragraph("Sources", styles["Smallx"]), Paragraph("16 datasets indépendants, distribués dans les catégories documentées", styles["Smallx"])],
                     [Paragraph("Données brutes", styles["Smallx"]), Paragraph("Conservées dans <b>data/raw</b>; non écrasées par le nettoyage", styles["Smallx"])],
                     [Paragraph("Sorties", styles["Smallx"]), Paragraph("CSV nettoyés par source, CSV préparés par source, rapports et manifeste", styles["Smallx"])],
                     [Paragraph("Règle de préparation", styles["Smallx"]), Paragraph("Aucune concaténation de schémas ou de cibles non compatibles", styles["Smallx"])]],
                    [35 * mm, 125 * mm], font=8, header=False),
              Spacer(1, 12 * mm), Paragraph("Élaboré à partir des artefacts du projet", styles["Sub"]), PageBreak()]

    story += [h1("1. Résumé exécutif"),
              body("Le projet suit une progression de type TDSP : acquisition et inventaire, compréhension des données, nettoyage documenté, puis préparation non destructive des jeux en vue de définir ensuite les cohortes et les modèles. Les 16 fichiers de données ne représentent pas une table homogène : leurs colonnes, unités, populations et variables cibles diffèrent. Les concaténer dans un unique CSV serait trompeur. Le pipeline livre donc un dataset préparé par source et un manifeste unique permettant de les retrouver."),
              body(f"La phase de nettoyage a terminé sans erreur déclarée pour {len(clean)} sources. La phase 5 a exécuté {int((prep['Status'] == 'Done').sum())} pipelines sur {len(prep)}. Elle produit pour chaque source des splits train/test, des matrices transformées et un préprocesseur sérialisé. D10 conserve sa ligne sans cible à part."),
              h2("Architecture des données"),
              table([["Étape", "Emplacement", "Contenu"],
                     ["Source", "data/raw/", "Fichiers tels qu'acquis; référence immuable du pipeline"],
                     ["Nettoyage", "data/cleaned/", "D1_cleaned.csv à D16_cleaned.csv, sans fusion"],
                      ["Préparation", "data/processed/phase5/<ID>/", "Matrices train/test, y, pipeline, noms de variables, affectations"],
                      ["Index global", "data/processed/phase5/preparation_manifest.csv", "Un catalogue des 16 dossiers indépendants"],
                      ["Audit", "reports/ et data/processed/phase5/", "Inventaire, compréhension, nettoyage, classes et préparation"]],
                    [30 * mm, 62 * mm, 93 * mm]), PageBreak()]

    story += [h1("2. Démarche TDSP et étapes du pipeline")]
    tdsp = [
        ("1. Compréhension métier", "Le projet porte sur la prédiction de cibles liées à plusieurs maladies chroniques. Chaque dataset répond à une question et une population propres; aucune cible commune n'est présumée."),
        ("2. Acquisition et inventaire", "Les sources sont listées dans reports/dataset_inventory.csv avec identifiant, catégorie, chemin, cible, source annoncée et remarques sur les écarts. reports/raw_manifest.csv conserve l'inventaire des fichiers bruts et leurs empreintes SHA-256."),
        ("3. Compréhension des données", "src/understanding.py calcule dimensions, types, valeurs manquantes, doublons, marqueurs '?' et espaces, puis produit des distributions de cibles, histogrammes et graphiques de manquants. Cette analyse ne doit pas modifier les observations."),
        ("4. Nettoyage", "src/cleaning.py applique d'abord strip aux valeurs textuelles et transforme '?' en valeurs manquantes, puis des règles ciblées. Les suppressions de doublons et les décisions spécifiques sont consignées dans reports/cleaning_report.csv."),
        ("5. Préparation", "Pour chaque source: recoder explicitement y, séparer X/y, créer un split train/test, ajuster imputation, encodage et standardisation sur le train seulement, scanner les fuites, mesurer le déséquilibre et enregistrer les artefacts. D15 utilise un split groupé par lesion_id et un chargement d'images par lots."),
        ("6. Modélisation et évaluation (à venir)", "Confirmer les décisions ouvertes, entraîner des modèles sur les représentations préparées, choisir des métriques adaptées aux classes et aux groupes, puis valider avec un protocole documenté. Seul le scanner diagnostique produit des scores univariés; aucun modèle final n'est entraîné ici."),
        ("7. Déploiement (à venir)", "Pas de modèle entraîné ni déployé dans cette phase. Un éventuel déploiement demandera une validation clinique, des contrôles de dérive, la gouvernance des données et une définition opérationnelle des utilisateurs."),
    ]
    for title, desc in tdsp:
        story.append(KeepTogether([h2(title), body(desc)]))
    story += [h2("Contrôles de qualité utilisés"),
              body("Le préprocesseur sklearn est ajusté sur X_train puis appliqué à X_test. Les recodages de y sont explicites et leurs mappings sont sauvegardés. Les données brutes et nettoyées sont conservées pour audit."), PageBreak()]

    story += [h1("3. Inventaire des datasets")]
    rows = [["ID", "Catégorie", "Nom", "Lignes brutes", "Cible"]]
    for _, r in inv.iterrows():
        rows.append([ptext(r["Dataset ID"], 20), ptext(r["Disease Category"], 40),
                     ptext(r["Dataset Name"], 70), ptext(r["Nb instances"], 15), ptext(r["Target Variable"], 50)])
    story += [table([[Paragraph(str(c), styles["TinyHead"] if i == 0 else styles["Tinyx"])
                      for c in row] for i, row in enumerate(rows)],
                    [12 * mm, 32 * mm, 69 * mm, 22 * mm, 50 * mm], font=6.5),
              Spacer(1, 4 * mm),
              body("Les valeurs de l'inventaire décrivent les tailles attendues ou déclarées à l'acquisition. Elles ne sont pas identiques aux lignes après le nettoyage, notamment lorsque des doublons sont retirés. Pour connaître le volume réellement préparé, consulter le rapport détaillé de préparation."),
              h2("Différences entre sources"),
              body("Les sources couvrent des données cardiovasculaires, hépatiques, diabétiques, rénales et dermatologiques. Elles mêlent variables numériques, catégorielles, questionnaire, données cliniques et métadonnées d'images. Certaines cibles sont binaires, d'autres multiclasses; D2 possède cinq niveaux d'origine, regroupés en binaire dans la phase 5. Les noms d'attributs et les codages ne sont pas normalisés à travers les sources."), PageBreak()]

    story += [h1("4. Nettoyage effectué et décisions documentées")]
    story.append(body("La règle commune retire les espaces aux bords des textes et rend le marqueur '?' visible sous forme manquante. Les règles spécifiques corrigent uniquement les cas explicitement documentés. Le détail complet (problème, colonnes, méthode, justification, avant/après) est conservé dans reports/cleaning_report.csv."))
    for _, r in clean.iterrows():
        dsid = ptext(r.get("Dataset ID", ""), 10)
        nm = ptext(r.get("Dataset Name", ""), 90)
        before, after = r.get("Number of Rows Before", ""), r.get("Number of Rows After", "")
        miss_before, miss_after = r.get("Number of Missing Values Before", ""), r.get("Number of Missing Values After", "")
        status = ptext(r.get("Cleaning Status", ""), 50)
        title = h2(f"{dsid} - {nm}")
        facts = (f"<b>État :</b> {status} | <b>Lignes :</b> {ptext(before,20)} -> {ptext(after,20)} | "
                 f"<b>Manquants avant/après :</b> {ptext(miss_before,20)} / {ptext(miss_after,20)}")
        content = [title, Paragraph(facts, styles["Smallx"]),
                   Paragraph(f"<b>Constats :</b> {ptext(r.get('Problem Detected',''),600)}", styles["Smallx"]),
                   Paragraph(f"<b>Traitement :</b> {ptext(r.get('Cleaning Method',''),600)}", styles["Smallx"]),
                   Paragraph(f"<b>Justification / limite :</b> {ptext(r.get('Justification',''),800)}", styles["Smallx"]),
                   Spacer(1, 2 * mm)]
        story.append(KeepTogether(content))
    story.append(PageBreak())

    story += [h1("5. Préparation réalisée: étapes 5.1 à 5.7")]
    story += [h2("5.1 - Séparer X et y"),
              body("Pour chaque ID, y est la cible configurée dans src/preparation.py et X contient les prédicteurs. Les cibles binaires explicites sont converties en 0/1; D2 regroupe 0 en sain et 1-4 en malade; D15/D16 utilisent LabelEncoder. D3/D5/D13/D14 utilisent provisoirement la classe automatique la plus grande et sont marqués AUTO (à confirmer). Chaque mapping source-vers-entier est enregistré en JSON. Les identifiants image_id et lesion_id de D15 sont exclus de X; lesion_id sert au groupement, image_id à retrouver le fichier. Unnamed: 0 est retirée de X pour D14 selon la décision documentée."),
              h2("5.2 - Diviser en train et test"),
              body("D1-D7, D9, D11-D14 et D16 utilisent une séparation stratifiée proche de 80/20, seed 42. D8 et D10 utilisent StratifiedGroupKFold par profil prédicteur afin qu'un profil répété ne traverse pas train/test; D15 utilise un split groupé par lesion_id. La ligne D10 sans cible est conservée séparément."),
              h2("5.3 - Imputer, encoder, standardiser"),
              body("Un ColumnTransformer comprend une branche numérique (imputation par médiane avec indicateurs de manquants, puis StandardScaler) et une branche catégorielle (imputation par modalité la plus fréquente avec indicateurs, puis OneHotEncoder(handle_unknown='ignore')). Les statistiques sont apprises uniquement sur X_train; X_test reçoit transform(). En validation croisée, le préprocesseur doit être placé dans un Pipeline pour être réajusté dans chaque fold."),
              h2("5.4 - Déséquilibre des classes"),
              body("Les effectifs de chaque classe sont calculés pour le jeu complet étiqueté, train et test. Le ratio maximum/minimum est reporté; un ratio d'au moins 1,5 déclenche une revue. Aucun sur-échantillonnage, sous-échantillonnage ou poids de classe n'est appliqué automatiquement. D15 est fortement déséquilibré (ratio observé 58,3); la stratégie doit être décidée avec la métrique et le modèle."),
              h2("5.5 - Sauvegarder"),
              body("Chaque source a son dossier data/processed/phase5/<ID>/: X_train_processed.npz, X_test_processed.npz, y_train.csv, y_test.csv, preprocessor.joblib, feature_names.json, target_mapping.json, split_assignments.csv, class_distribution.csv et leakage_scan.csv. Le fichier global leakage_scan_all.csv rassemble les diagnostics. Le vérificateur écrit verification_report.csv et arrête le pipeline si un contrôle échoue. Les lignes non étiquetées sont exportées à part."),
              h2("5.6 - Généraliser aux 16 datasets et laisser les choix ouverts"),
              body("Le mode sans_fuite parcourt les 16 sources sans les concaténer. D4/time est exclu faute de disponibilité confirmée; D7 exclut prudemment les colonnes à forte association; D12/id et D14/Unnamed: 0 sont exclus. D8 et D10 sont groupés par profil prédicteur; les profils D10 à cibles contradictoires restent conservés et signalés. Le mode fidele_article conserve D4/time, D12/id et les colonnes D7 suspectes pour reproduction. En mode fidèle, D12/id est une fuite connue: ne pas utiliser ces résultats pour juger un modèle. D5 conserve selector comme cible provisoire dont la sémantique reste à confirmer."),
              h2("Scanner de fuite et décision à revoir"),
              body("Avant les exclusions, chaque colonne (sauf identifiants D15) est évaluée seule: arbre de profondeur 3, CV à 5 plis, balanced_accuracy. Un score >= 0,95 marque une colonne suspecte; celles de D7 sont exclues prudemment en sans_fuite. Les imputers ajoutent des indicateurs de manquants. Decision Status passe aussi à « À revoir » si le ratio de classes >= 1,5 ou si des profils répétés portent des cibles contradictoires."),
              KeepTogether([h2("5.7 - Images D15"),
                            body("Les 10 015 images sont reliées au split, groupé par lesion_id. La matrice tabulaire contient age, sex, localization et dx_type; aucun pixel n'y est inclus. Pour un modèle image, ne pas ajouter dx_type sans justification. Le ratio de classes est 58,3; le test ne contient que 23 df et 29 vasc. iterer_lots_images() charge les images à la demande en RGB 224x224, pixels dans [0,1], par lots configurables.")]),
              body("Les 16 datasets restent indépendants. Le manifeste global indexe les sorties, il ne constitue pas une table clinique fusionnée."),
              ]
    rows = [["ID", "Train", "Test", "Sans y", "Cible", "Ratio max/min", "Exécution", "Décisions"]]
    for _, r in prep.iterrows():
        rows.append([r.get("Dataset ID", ""), r.get("Train Rows", ""), r.get("Test Rows", ""),
                     r.get("Rows Without Target", ""), r.get("Target", ""),
                     r.get("Imbalance Ratio Max/Min", ""), r.get("Status", ""), r.get("Decision Status", "")])
    split_table = table([[Paragraph(ptext(c, 50), styles["TinyHead"] if i == 0 else styles["Tinyx"])
                          for c in row] for i, row in enumerate(rows)],
                        [10 * mm, 15 * mm, 15 * mm, 13 * mm, 21 * mm, 20 * mm, 16 * mm, 30 * mm], font=6.5)
    story.append(KeepTogether([h2("Résumé du split et du déséquilibre"), split_table]))
    story += [Spacer(1, 4 * mm),
              body("Le rapport data/processed/phase5/preparation_report.csv et chaque class_distribution.csv contiennent les effectifs détaillés. Le manifeste indexe les dossiers par source."),
              h2("Choix différés"),
              body("La stratégie de rééquilibrage reste ouverte; aucune méthode n'est imposée par le ratio seul. La cible D5, le risque de fuite de D7, la définition de l'objectif D2 et la taille d'image de D15 doivent être confirmés avant de comparer des modèles."), PageBreak()]

    story += [h1("6. Risques, ambiguïtés et précautions")]
    risks = [
        ("D1 et D3 - doublons", "Le nettoyage réduit D1 de 1 190 à 918 lignes et D3 de 1 025 à 302. D3 est particulièrement sensible: les sources décrivent une concentration extrême de doublons et la suppression peut effacer des observations distinctes si la provenance n'est pas vérifiée. Ne pas comparer les scores aux publications sans rapprocher les versions et les populations."),
        ("Zéros convertis en manquants", "Pour D1, D3 et D9, certains zéros ont été traités comme codes manquants ou valeurs impossibles. Ce sont des hypothèses de domaine, pas des faits confirmés par les dictionnaires de données. Garder ces décisions traçables et faire une analyse de sensibilité."),
        ("D2 - cible binaire", "La cible est recodée en 0 (num=0, sain) et 1 (num=1-4, malade) pour comparer le protocole de l'article. Conserver le mapping et vérifier cette définition avant toute conclusion."),
        ("D4 - durée de suivi", "time est exclue en mode sans_fuite faute de confirmation de sa disponibilité au moment de prédiction; le mode fidèle la conserve pour reproduction."),
        ("D5 - cible de découpage", "selector est un marqueur de sélection/découpage et non un diagnostic; drinks reste dans X. L'objectif de prédiction doit être revalidé avec la source avant d'interpréter un modèle."),
        ("D7 - manquants conditionnels", "Les valeurs absentes semblent parfois liées au parcours clinique et à la classe. Une imputation générique ou l'utilisation de variables postérieures à la cible pourrait créer des biais ou une fuite."),
        ("D8 - profils répétés", "Les profils prédicteurs identiques sont conservés, mais groupés lors du split pour empêcher leur recouvrement entre train et test."),
        ("D12 - fuite par id", "id=0-249 correspond à ckd et id=250-399 à notckd selon le contrôle du projet. Le scan univarié doit le signaler avant exclusion; le mode sans_fuite l'enlève des variables."),
        ("D7 - fuite probable", "Les colonnes de stade, traitement, issue et délais sont exclues par hypothèse en mode sans_fuite; ces hypothèses sont à confirmer. Le scanner trouve aussi d'autres colonnes très prédictives après exclusions; vérifier leur temporalité."),
        ("D14 - colonne d'index", "La colonne Unnamed: 0 est écartée des variables préparées car elle est corrélée à la cible et reflète probablement l'ordre des lignes. Cette règle est appliquée dans les deux modes."),
        ("D15 - images et déséquilibre", "Le split est groupé par lesion_id et les identifiants ne sont pas predictors. Le ratio de classe maximum/minimum est 58,3. dx_type est un proxy potentiel. Le redimensionnement 224x224 est provisoire; la stratégie d'apprentissage reste à décider."),
        ("D10 - labels et valeurs atypiques", "19 profils prédicteurs répétés portent des cibles contradictoires (38 lignes); ils restent conservés, groupés dans le split, et nécessitent une revue des labels."),
    ]
    for title, desc in risks:
        story += [h2(title), body(desc)]
    story += [h2("Principe d'interprétation"),
              body("Les jeux publics sont ici préparés pour une analyse exploratoire et académique. Le pipeline n'établit pas la qualité clinique, la représentativité ni l'aptitude à prendre une décision médicale. Les hypothèses du nettoyage doivent être réévaluées avec les dictionnaires de variables et la provenance des sources."), PageBreak()]

    story += [h1("7. Vérification et prochaines étapes")]
    checks = [
        "Les 16 IDs sont présents dans l'inventaire, les rapports et les fichiers attendus.",
        "Les 16 jeux ont des matrices transformées train/test, des cibles recodées, des mappings et un pipeline sauvegardé.",
        "Le préprocesseur est ajusté sur le train seulement; les matrices de sortie ont été contrôlées pour NaN/Inf.",
        "D8/D10 empêchent le recouvrement des profils répétés entre train/test; D15 contrôle la disjonction des lesion_id.",
        "D12/id est détecté avant exclusion; D10 conserve sa ligne sans cible à part; les classes/ratios sont exportés sans rééchantillonnage automatique.",
        "La structure du notebook a été vérifiée comme JSON valide; seules les nouvelles cellules de préparation sont destinées à l'exécution pour cette phase.",
    ]
    for item in checks:
        story.append(body("- " + item))
    story += [h2("Séquence recommandée après cette phase"),
              body("1. Confirmer les cibles et hypothèses métier restantes (D2, D5, D7, D13/D14).<br/>2. Revoir les labels contradictoires de D10 et documenter le split groupé de D8.<br/>3. Choisir des métriques adaptées et décider si le rééquilibrage est justifié.<br/>4. D15: séparer image et tabulaire; conserver la CV groupée par lesion_id.<br/>5. Utiliser src/modeling_data.py afin d'ajuster le préprocesseur dans chaque fold, jamais sur le test.<br/>6. Évaluer indépendamment et versionner les limites."),
              h2("Fichiers du pipeline"),
                body("Notebook : notebooks/00_inventaire.ipynb.ipynb<br/>Acquisition : src/acquisition.py<br/>Compréhension : src/understanding.py et reports/understanding_report.csv<br/>Nettoyage : src/cleaning.py et reports/cleaning_report.csv<br/>Préparation et splits bruts pour CV : src/preparation.py<br/>Scan de fuite : src/leakage_scan.py<br/>Vérification des artefacts : src/verification.py<br/>Mode sans fuite : data/processed/phase5/<br/>Mode fidèle article : data/processed/phase5_article/<br/>Sources brutes : reports/raw_manifest.csv et data/raw/"),
              Spacer(1, 5 * mm), body("Fin du rapport. Aucune performance de modèle n'est revendiquée dans cet état du projet.")]

    doc = SimpleDocTemplate(OUT, pagesize=A4, rightMargin=18*mm, leftMargin=18*mm,
                            topMargin=17*mm, bottomMargin=20*mm,
                            title="Pipeline TDSP - préparation des données", author="Projet maladies chroniques")
    doc.build(story, onFirstPage=footer, onLaterPages=footer)
    return OUT


if __name__ == "__main__":
    print(build())
