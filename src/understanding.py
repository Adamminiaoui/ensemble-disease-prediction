"""Analyse des 16 datasets : résumé, problèmes cachés, graphiques. Ne modifie aucune donnée."""
import math
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from src.acquisition import RACINE, charger, charger_inventaire

DOSSIER_FIGURES = os.path.join(RACINE, "reports", "figures")
CHEMIN_RAPPORT = os.path.join(RACINE, "reports", "understanding_report.csv")
SEPARATEUR = chr(44) + chr(32)     # une virgule suivie d'un espace

# Nom de la colonne cible de chaque dataset (trouvé et vérifié en Phase 3)
COLONNE_CIBLE = {
    "D1": "target", "D2": "num", "D3": "target", "D4": "death_event",
    "D5": "selector", "D6": "Selector", "D7": "Cancer", "D8": "class",
    "D9": "Outcome", "D10": "Diabetic", "D11": "Class", "D12": "classification",
    "D13": "Class", "D14": "target", "D15": "dx", "D16": "class",
}


def resume_dataset(df):
    """Taille, types, manquants, doublons. Ne modifie pas df."""
    return {
        "Lignes": df.shape[0],
        "Colonnes": df.shape[1],
        "Colonnes numériques": len(df.select_dtypes(include="number").columns),
        "Colonnes texte": len(df.select_dtypes(exclude="number").columns),
        "Valeurs manquantes": int(df.isnull().sum().sum()),
        "Doublons": int(df.duplicated().sum()),
    }


def problemes_caches(df):
    """Détecte ce que isnull() ne voit pas : '?', espaces, nombres lus comme texte."""
    nb_interrogation = 0
    nb_espaces = 0
    nombres_en_texte = []
    for colonne in df.select_dtypes(exclude="number").columns:
        texte = df[colonne].dropna().astype(str)
        nb_interrogation += int((texte.str.strip() == "?").sum())
        nb_espaces += int((texte != texte.str.strip()).sum())
        converti = pd.to_numeric(texte.str.strip(), errors="coerce")
        if len(texte) > 0 and converti.notnull().mean() > 0.8:
            nombres_en_texte.append(colonne)
    liste_texte = SEPARATEUR.join(nombres_en_texte)
    resultat = {}
    resultat["Cases '?'"] = nb_interrogation
    resultat["Cases avec espaces/tabulations"] = nb_espaces
    resultat["Colonnes nombres lus comme texte"] = liste_texte or "aucune"
    return resultat


def graphique_cible(df, cible, dataset_id, dossier):
    """Barres : nombre de lignes dans chaque classe."""
    comptes = df[cible].astype(str).str.strip().value_counts()
    plt.figure(figsize=(6, 4))
    sns.barplot(x=comptes.index, y=comptes.values)
    plt.title(f"{dataset_id} - répartition de {cible}")
    plt.tight_layout()
    plt.savefig(os.path.join(dossier, f"{dataset_id}_cible.png"))
    plt.close()


def graphique_histogrammes(df, dataset_id, dossier, max_colonnes=12):
    """Un histogramme par colonne numérique (12 au maximum)."""
    colonnes = list(df.select_dtypes(include="number").columns[:max_colonnes])
    if not colonnes:
        return
    lignes = math.ceil(len(colonnes) / 4)
    fig, axes = plt.subplots(lignes, 4, figsize=(16, 3 * lignes))
    axes = np.array(axes).reshape(-1)
    for i, colonne in enumerate(colonnes):
        sns.histplot(df[colonne].dropna(), ax=axes[i])
        axes[i].set_title(colonne)
    for j in range(len(colonnes), len(axes)):
        axes[j].set_visible(False)
    plt.tight_layout()
    plt.savefig(os.path.join(dossier, f"{dataset_id}_histogrammes.png"))
    plt.close()


def graphique_manquants(df, dataset_id, dossier):
    """Barres : valeurs manquantes par colonne (seulement s'il y en a)."""
    manquants = df.isnull().sum()
    manquants = manquants[manquants > 0].sort_values()
    if manquants.empty:
        return
    plt.figure(figsize=(7, max(3, 0.3 * len(manquants))))
    plt.barh(manquants.index, manquants.values)
    plt.title(f"{dataset_id} - valeurs manquantes par colonne")
    plt.tight_layout()
    plt.savefig(os.path.join(dossier, f"{dataset_id}_manquants.png"))
    plt.close()


def lancer_understanding(dossier_figures=DOSSIER_FIGURES, chemin_rapport=CHEMIN_RAPPORT):
    """Analyse les 16 datasets, enregistre les graphiques et écrit le rapport."""
    os.makedirs(dossier_figures, exist_ok=True)
    os.makedirs(os.path.dirname(chemin_rapport), exist_ok=True)
    inventaire = charger_inventaire()
    lignes = []
    for _, ligne in inventaire.iterrows():
        dataset_id = ligne["Dataset ID"]
        ligne_rapport = {"Dataset ID": dataset_id}
        try:
            df = charger(dataset_id)
            ligne_rapport.update(resume_dataset(df))
            ligne_rapport.update(problemes_caches(df))
            graphique_cible(df, COLONNE_CIBLE[dataset_id], dataset_id, dossier_figures)
            graphique_histogrammes(df, dataset_id, dossier_figures)
            graphique_manquants(df, dataset_id, dossier_figures)
            ligne_rapport["Statut"] = "OK"
        except Exception as erreur:          # une erreur n'arrête pas les autres
            ligne_rapport["Statut"] = "ERREUR : " + str(erreur)[:80]
        lignes.append(ligne_rapport)
    rapport = pd.DataFrame(lignes)
    rapport.to_csv(chemin_rapport, index=False, encoding="utf-8-sig")
    return rapport
