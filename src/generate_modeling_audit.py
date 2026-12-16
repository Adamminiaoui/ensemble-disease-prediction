"""Génère un audit modeling à partir des rapports Phase 5 actuels."""
from __future__ import annotations

import os
from xml.sax.saxutils import escape

import pandas as pd
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import mm
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, PageBreak, KeepTogether

from src.acquisition import RACINE

REPORT = os.path.join(RACINE, "data", "processed", "phase5", "preparation_report.csv")
CLEAN = os.path.join(RACINE, "reports", "cleaning_report.csv")
OUT_MD = os.path.join(RACINE, "reports", "audit_datasets_modeling.md")
OUT_PDF = os.path.join(RACINE, "output", "pdf", "audit_detaille_datasets_modeling.pdf")

NOTES = {
    "D1": ("272 lignes ont été supprimées (1 190 vers 918). Les zéros de cholesterol et resting bp s sont convertis en manquants sur hypothèse clinique non confirmée.", "Vérifier la provenance des répétitions et garder une analyse de sensibilité; les effectifs ne sont pas comparables directement à l'article."),
    "D2": ("La cible num est regroupée en binaire: 0 sain, 1-4 malade. Le fichier donne 164/139, avec six valeurs manquantes dans le jeu nettoyé; l'article compte un cas de plus dans le groupe positif.", "Confirmer le regroupement et le décalage avec la source. Conserver le mapping et les métriques binaires."),
    "D3": ("723 répétitions sont supprimées (1 025 vers 302); la réduction d'effectif est majeure. La classe positive est AUTO et les transformations ca=4/thal=0 reposent sur une hypothèse.", "Confirmer la structure de copies du fichier source et la classe positive. Ne pas comparer directement le score à l'article."),
    "D4": ("299 lignes, classes 203/96, ratio 2,115. time est une durée de suivi; elle est exclue du mode sans_fuite, faute de preuve qu'elle soit disponible avant prédiction, et conservée dans le mode fidèle.", "Faire des résultats sans_fuite le baseline. Réintroduire time uniquement si son accessibilité temporelle est documentée."),
    "D5": ("selector est la cible provisoire, mais ressemble à un marqueur de partition; UCI décrit drinks. La sémantique de la cible et le rôle de drinks ne sont donc pas établis.", "Résoudre l'objectif de prédiction avec la définition de l'étude avant toute conclusion. Classe positive également à confirmer."),
    "D6": ("13 répétitions supprimées; quatre valeurs A/G Ratio manquantes. Ratio de classes 2,476. Le statut est maintenant À revoir pour obliger la décision sur métriques et déséquilibre.", "Rapporter balanced accuracy, macro-F1 et métriques par classe; comparer la sensibilité à la suppression des lignes."),
    "D7": ("3 894 cellules manquantes à motif potentiellement structurel. Les colonnes du scan univarié à forte association sont exclues prudemment en sans_fuite; les imputers ajoutent maintenant des indicateurs. La validité métier des variables restantes reste à revoir.", "Valider temporalité et rôle clinique des prédicteurs, puis comparer le modèle de variables conservatrices avec une variante documentée. Confirmer l'interprétation des absences structurelles."),
    "D8": ("269 lignes ont un profil prédicteur répété. Le split est maintenant groupé par profil et aucune signature X ne traverse train/test; les doublons ne sont pas supprimés.", "Pour la CV, transmettre les groupes au StratifiedGroupKFold. Interpréter les résultats comme généralisation à des profils non vus."),
    "D9": ("Les zéros de cinq mesures sont considérés comme manquants; Insulin a 374 valeurs sur 768 (environ 49%). Cette règle médicale est une hypothèse non confirmée par le dictionnaire.", "Vérifier le code des zéros; rapporter les métriques de la classe minoritaire et contrôler le rôle des indicateurs de manque."),
    "D10": ("952 vers 321 après nettoyage; 320 lignes ont une cible. L'audit trouve 19 profils prédicteurs répétés avec des cibles contradictoires (38 lignes). Le split est maintenant groupé par profil, sans supprimer ces cas.", "Revoir les 38 lignes avec la source: ne pas corriger ni supprimer arbitrairement. Garder la ligne sans cible à part et documenter la décision de labels."),
    "D11": ("1 146 observations après retrait de cinq répétitions; ratio 1,122, sans alerte majeure de balance.", "Dataset adapté à un baseline; confirmer le sens de la cible et reporter une matrice de confusion."),
    "D12": ("id sépare quasi parfaitement CKD/notCKD et est exclu en sans_fuite. Le ratio de classes est 1,667; le statut est maintenant À revoir pour expliciter métriques et stratégie. Le mode fidèle conserve la fuite connue.", "Utiliser sans_fuite pour évaluer. Ne jamais interpréter les scores fidèle_article comme preuve de généralisation."),
    "D13": ("400 lignes; ratio 1,667; classe positive AUTO. La provenance du fichier new_model.csv et d'éventuels prétraitements antérieurs restent à confirmer.", "Documenter l'origine, l'unité d'observation, la définition de cible et tout traitement effectué avant acquisition."),
    "D14": ("90 lignes seulement. Unnamed: 0 est exclue car elle suit l'ordre de classe; la cible positive est AUTO.", "Ne pas réintroduire l'index; fixer la classe positive. Les métriques seront très incertaines avec 18 lignes de test."),
    "D15": ("10 015 images, sept classes, ratio 58,304; les lésions sont disjointes entre train/test. Le split image est groupé par lesion_id. Les quatre variables tabulaires se répètent entre lésions, ce qui est attendu; dx_type reste un proxy possible.", "Séparer l'expérience image de la baseline tabulaire. Pour l'image, utiliser les pixels, CV groupée par lesion_id, macro-F1 et rappel par classe; ne pas fournir dx_type au modèle image sans justification."),
    "D16": ("366 lignes, six classes; classe minoritaire 20 cas, ratio 5,6. Huit âges sont manquants et un âge vaut zéro sans interprétation certaine.", "Attendre une forte incertitude de la classe rare; utiliser métriques par classe et CV stratifiée répétée si les folds restent représentatifs."),
}


def _text(value):
    if pd.isna(value):
        return ""
    return escape(str(value)).replace("\n", "<br/>")


def _footer(canvas, doc):
    canvas.saveState()
    w, _ = A4
    canvas.setStrokeColor(colors.HexColor("#D6E0E5"))
    canvas.line(18 * mm, 14 * mm, w - 18 * mm, 14 * mm)
    canvas.setFont("Helvetica", 7)
    canvas.setFillColor(colors.HexColor("#52606D"))
    canvas.drawString(18 * mm, 9 * mm, "Chronic Disease Project | Audit pré-modeling | TDSP")
    canvas.drawRightString(w - 18 * mm, 9 * mm, f"Page {doc.page}")
    canvas.restoreState()


def build():
    report = pd.read_csv(REPORT, encoding="utf-8-sig").set_index("Dataset ID")
    cleaning = pd.read_csv(CLEAN, encoding="utf-8-sig").set_index("Dataset ID")
    os.makedirs(os.path.dirname(OUT_PDF), exist_ok=True)
    lines = [
        "# Audit détaillé des datasets avant la phase modeling", "",
        "**Projet :** Chronic Disease Project - méthodologie TDSP  ",
        "**Date :** 29 novembre 2026  ",
        "**Périmètre :** inventaire, compréhension, nettoyage, préparation, splits, préprocesseurs et accès modeling.", "",
        "## Conclusion exécutive", "",
        "Le pipeline passe les contrôles techniques Phase 5 dans les deux modes. Les splits D8/D10 sont désormais groupés par profil répété, D15 par lésion; D4/time et les colonnes D7 très associées sont exclus prudemment en sans_fuite. Les imputers ajoutent des indicateurs de valeurs manquantes. Les rapports signalent les décisions restantes au lieu de masquer les incertitudes.", "",
        "Le socle est accessible à la phase modeling exploratoire. D10 nécessite encore une revue de labels (19 profils répétés contradictoires, 38 lignes); les décisions cliniques et de cible D5, D7 et autres restent à documenter avant comparaison finale.", "",
        "## Contrôles techniques", "",
        "- Compréhension et nettoyage terminés pour les 16 datasets.",
        "- Vérificateur Phase 5 exécuté pour sans_fuite et fidele_article; résultats détaillés dans chaque verification_report.csv.",
        "- Les transformations enregistrées se reconstruisent depuis les splits bruts; le prétraitement s'ajuste dans le Pipeline pour une CV valide.",
        "- D10 conserve sa ligne sans cible hors apprentissage supervisé; les profils à labels contradictoires restent présents et groupés.",
        "- D15 conserve les lésions séparées entre train et test et associe les 10 015 images aux chemins locaux.", "",
        "## Recommandations générales modeling", "",
        "- Utiliser charger_donnees_modeling() et construire_pipeline_modeling() de src/modeling_data.py.",
        "- Pour la CV, ajuster imputation, indicateurs, catégories et échelles dans chaque fold via le Pipeline; ne pas utiliser X_train_processed comme entrée de CV.",
        "- Garder le test final à l'écart de la sélection; reporter balanced accuracy, macro-F1 et métriques par classe pour les données déséquilibrées.",
        "- Utiliser des folds groupés pour D8, D10 et D15; pour D15, le groupe est lesion_id.",
        "- Utiliser sans_fuite comme base d'évaluation. fidele_article conserve la fuite connue D12/id.", "",
        "## Audit dataset par dataset", "",
    ]
    story = [Spacer(1, 18 * mm), Paragraph("AUDIT DES DATASETS", STYLES["TitleX"]),
             Paragraph("Risques et conditions d'accès à la phase modeling | 29 novembre 2026", STYLES["SubX"]),
             Spacer(1, 5 * mm), Paragraph("Conclusion exécutive", STYLES["H1X"]),
             Paragraph("Le socle technique est reproductible et accessible pour des expériences exploratoires. Les décisions de cible, labels contradictoires et validité métier doivent rester visibles avant toute conclusion finale.", STYLES["CalloutX"]),
             Paragraph("Contrôles techniques et protocole", STYLES["H1X"])]
    for line in lines[12:20]:
        story.append(Paragraph("• " + _text(line[2:]) if line.startswith("- ") else _text(line), STYLES["BodyX"]))
    story.extend([PageBreak(), Paragraph("Audit dataset par dataset", STYLES["H1X"])])

    for i in range(1, 17):
        ds = f"D{i}"
        row = report.loc[ds]
        obs, action = NOTES[ds]
        c = cleaning.loc[ds]
        stats = (f"Brut: {int(row['Raw Rows'])}; après nettoyage: {int(row['Original Rows'])}; "
                 f"étiquetées: {int(row['Rows With Target'])}; train/test: {int(row['Train Rows'])}/{int(row['Test Rows'])}. "
                 f"Cible: {row['Target']}; classes: {row['Classes']} ({row['Class Counts']}); "
                 f"ratio max/min: {float(row['Imbalance Ratio Max/Min']):.3f}. "
                 f"Split: {row['Split Method']}. Décision: {row['Decision Status']}.")
        card = [Paragraph(f"{ds} - {_text(row['Dataset Name'])}", STYLES["H2X"]),
                Paragraph(_text(stats), STYLES["SmallX"]),
                Paragraph("Constat", STYLES["LabelX"]), Paragraph(_text(obs), STYLES["BodyX"]),
                Paragraph("Action modeling", STYLES["LabelX"]), Paragraph(_text(action), STYLES["BodyX"])]
        story.append(KeepTogether(card))
        lines += [f"### {ds} - {row['Dataset Name']}", "",
                  f"- **Effectifs :** {int(row['Raw Rows'])} brutes; {int(row['Original Rows'])} après nettoyage; {int(row['Rows With Target'])} étiquetées; {int(row['Train Rows'])}/{int(row['Test Rows'])} train/test.",
                  f"- **Cible et classes :** {row['Target']}; {row['Classes']} classes; {row['Class Counts']}; ratio max/min {float(row['Imbalance Ratio Max/Min']):.3f}.",
                  f"- **Split :** {row['Split Method']}; statut de décision: {row['Decision Status']}.",
                  f"- **Constat :** {obs}", f"- **Action :** {action}", ""]
        if i < 16 and i % 2 == 0:
            story.append(PageBreak())

    lines.extend([
        "## Conditions avant résultats définitifs", "",
        "1. D10: revoir les 38 lignes dont les profils répétés ont des cibles contradictoires.",
        "2. D5: confirmer la cible; D7: valider la temporalité et le sens métier des variables restantes.",
        "3. D4: n'utiliser time que si sa disponibilité au moment de prédiction est démontrée.",
        "4. D6/D12/D15/D16: annoncer les métriques adaptées et la stratégie face au déséquilibre.",
        "5. D15: séparer expérience image et tabulaire; conserver les groupes lesion_id en CV.",
        "6. Garder le mode fidèle séparé des résultats sans fuite; D12/id est une fuite connue.", "",
        "**Conclusion :** les sorties sont utilisables pour commencer le modeling exploratoire. Les limites ci-dessus conditionnent toute comparaison ou interprétation finale."
    ])
    with open(OUT_MD, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    doc = SimpleDocTemplate(OUT_PDF, pagesize=A4, rightMargin=18*mm, leftMargin=18*mm,
                            topMargin=16*mm, bottomMargin=20*mm,
                            title="Audit détaillé des datasets avant modeling",
                            author="Chronic Disease Project - TDSP")
    doc.build(story, onFirstPage=_footer, onLaterPages=_footer)
    return OUT_MD, OUT_PDF


STYLES = getSampleStyleSheet()
STYLES.add(ParagraphStyle(name="TitleX", parent=STYLES["Title"], fontName="Helvetica-Bold", fontSize=23, leading=28, textColor=colors.HexColor("#12304A"), alignment=0, spaceAfter=7))
STYLES.add(ParagraphStyle(name="SubX", parent=STYLES["Normal"], fontSize=9, leading=13, textColor=colors.HexColor("#476174"), spaceAfter=9))
STYLES.add(ParagraphStyle(name="H1X", parent=STYLES["Heading1"], fontName="Helvetica-Bold", fontSize=15, leading=19, textColor=colors.HexColor("#12304A"), spaceBefore=5, spaceAfter=8))
STYLES.add(ParagraphStyle(name="H2X", parent=STYLES["Heading2"], fontName="Helvetica-Bold", fontSize=11, leading=14, textColor=colors.HexColor("#087E8B"), spaceBefore=7, spaceAfter=4, keepWithNext=True))
STYLES.add(ParagraphStyle(name="BodyX", parent=STYLES["BodyText"], fontName="Helvetica", fontSize=8.2, leading=11, textColor=colors.HexColor("#263238"), spaceAfter=4))
STYLES.add(ParagraphStyle(name="SmallX", parent=STYLES["BodyText"], fontName="Helvetica", fontSize=7.3, leading=9.5, textColor=colors.HexColor("#34495A"), spaceAfter=3))
STYLES.add(ParagraphStyle(name="LabelX", parent=STYLES["BodyText"], fontName="Helvetica-Bold", fontSize=7.8, leading=10, textColor=colors.HexColor("#087E8B"), spaceBefore=2, spaceAfter=2))
STYLES.add(ParagraphStyle(name="CalloutX", parent=STYLES["BodyText"], fontName="Helvetica-Bold", fontSize=9, leading=13, textColor=colors.HexColor("#12304A"), backColor=colors.HexColor("#E8F3F5"), borderColor=colors.HexColor("#B8DDE1"), borderWidth=.5, borderPadding=8, spaceAfter=8))


if __name__ == "__main__":
    print(*build(), sep="\n")
