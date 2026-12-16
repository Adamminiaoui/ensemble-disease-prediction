"""Fonctions pour retrouver et lire les fichiers de data/raw."""
import glob
import os
import pandas as pd

# Racine du projet = le dossier qui contient "src".
# Ainsi le code marche quel que soit le dossier depuis lequel on le lance.
RACINE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CHEMIN_INVENTAIRE = os.path.join(RACINE, "reports", "dataset_inventory.csv")


def lire_csv(chemin):
    """Lit un CSV en essayant plusieurs encodages (D7 est en cp1252)."""
    for encodage in ["utf-8", "cp1252", "latin-1"]:
        try:
            return pd.read_csv(chemin, encoding=encodage)
        except UnicodeDecodeError:
            continue


def trouver_fichier(dataset_id, dossier):
    """Renvoie le chemin du CSV à analyser pour un dataset."""
    dossier = os.path.join(RACINE, dossier)
    if dataset_id == "D15":
        # D15 = images : on lit seulement la table des diagnostics
        return os.path.join(dossier, "HAM10000_metadata.csv")
    fichiers = glob.glob(os.path.join(dossier, "*.csv"))
    return fichiers[0] if fichiers else None


def charger_inventaire():
    """Lit la liste des 16 datasets."""
    return pd.read_csv(CHEMIN_INVENTAIRE)


def charger(dataset_id):
    """Charge un dataset brut à partir de son ID (ex : 'D3')."""
    inventaire = charger_inventaire()
    ligne = inventaire[inventaire["Dataset ID"] == dataset_id].iloc[0]
    return lire_csv(trouver_fichier(dataset_id, ligne["File Path"]))
