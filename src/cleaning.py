"""Nettoyage des 16 datasets : règles communes, règles spécifiques, décisions."""
import os
import numpy as np
import pandas as pd
from src.acquisition import RACINE, charger

DOSSIER_NETTOYE = os.path.join(RACINE, "data", "cleaned")
CHEMIN_RAPPORT = os.path.join(RACINE, "reports", "cleaning_report.csv")


# ---------- 1. Règle commune (tous les datasets) ----------
def nettoyage_commun(df):
    """Enlève les espaces/tabulations des textes et rend les '?' visibles."""
    df = df.copy()                       # on ne touche jamais au tableau reçu
    for colonne in df.select_dtypes(exclude="number").columns:
        df[colonne] = df[colonne].map(lambda v: v.strip() if isinstance(v, str) else v)
    return df.replace({"?": np.nan})


# ---------- 2. Règles spécifiques (un dataset chacune) ----------
def regle_d1(df):
    """D1 : cholesterol=0 et resting bp s=0 sont impossibles."""
    df = df.copy()
    df["cholesterol"] = df["cholesterol"].replace(0, np.nan)
    df["resting bp s"] = df["resting bp s"].replace(0, np.nan)
    return df

def regle_d3(df):
    """D3 : ca=4 et thal=0 sont des codes de manquants cachés."""
    df = df.copy()
    df["ca"] = df["ca"].replace(4, np.nan)
    df["thal"] = df["thal"].replace(0, np.nan)
    return df

def regle_d9(df):
    """D9 : des zéros physiologiquement impossibles sont des manquants."""
    df = df.copy()
    for colonne in ["Glucose", "BloodPressure", "SkinThickness", "Insulin", "BMI"]:
        df[colonne] = df[colonne].replace(0, np.nan)
    return df

def regle_d10(df):
    """D10 : variantes de saisie dans BPLevel, RegularMedicine, Pdiabetes."""
    df = df.copy()
    df["BPLevel"] = df["BPLevel"].str.lower()
    df["RegularMedicine"] = df["RegularMedicine"].replace("o", np.nan)
    df["Pdiabetes"] = df["Pdiabetes"].replace("0", "no")
    return df

def regle_d12(df):
    """D12 : pcv, wc, rc sont des nombres lus comme texte."""
    df = df.copy()
    for colonne in ["pcv", "wc", "rc"]:
        df[colonne] = pd.to_numeric(df[colonne])
    return df

def regle_d15(df):
    """D15 : 'unknown' signifie information absente."""
    df = df.copy()
    for colonne in ["sex", "localization"]:
        df[colonne] = df[colonne].replace("unknown", np.nan)
    return df

REGLES_SPECIFIQUES = {"D1": regle_d1, "D3": regle_d3, "D9": regle_d9,
                      "D10": regle_d10, "D12": regle_d12, "D15": regle_d15}


# ---------- 3. Décisions (une entrée par dataset) ----------
AUCUN = "Aucun probleme detecte necessitant une modification."

DECISIONS = {
    "D1": {"nom": "Heart Disease Dataset (Comprehensive)", "supprimer_doublons": True,
           "probleme": "272 doublons exacts ; cholesterol=0 (172) et resting bp s=0 (1) = zeros impossibles",
           "colonnes": "cholesterol, resting bp s ; toutes les colonnes (doublons)",
           "methode": "zeros remplaces par NaN ; doublons exacts supprimes (garde la 1re copie)",
           "justification": ("Chaque profil est repete au plus 2 fois. Doublons supprimes pour eviter la fuite entre "
                             "train et test. L'article utilise 1190 lignes : scores non directement comparables. "
                             "Zeros impossibles deduits de la medecine, non confirmes par la documentation. "
                             "Cible stable (53%/47% -> 55%/45%). Imputation en Phase 5.")},
    "D2": {"nom": "Health care: Heart attack possibility", "supprimer_doublons": False,
           "probleme": "6 manquants (ca 4, thal 2), vraies cases vides ; cible num a 5 valeurs",
           "colonnes": "ca, thal, num",
           "methode": "nettoyage commun seul ; aucune valeur modifiee",
           "justification": ("Manquants deja visibles. Cible a 5 valeurs : regroupement binaire a decider en Phase 5 "
                             "(0 vs 1-4 = 164/139, article 165/138). Codage de thal different de D3 : ne jamais melanger.")},
    "D3": {"nom": "Heart Disease Dataset", "supprimer_doublons": True,
           "probleme": "723 doublons exacts ; ca=4 (4 patients) et thal=0 (2 patients) = manquants caches probables",
           "colonnes": "toutes les colonnes (doublons) ; ca, thal",
           "methode": "ca=4 et thal=0 remplaces par NaN ; 723 doublons exacts supprimes (garde la 1re copie)",
           "justification": ("Les 14 colonnes dont 4 continues sont identiques : copies reelles, pas des patients "
                             "differents. Supprimes pour eviter la fuite entre train et test. "
                             "L'article utilise 1025 lignes : scores non directement comparables. "
                             "Risque connu : 1 patient du Cleveland (303) potentiellement retire a tort. "
                             "ca=4 et thal=0 sont des codes de manquants probables (4 et 2 patients) : "
                             "rendus visibles, imputation reportee a la Phase 5.")},
    "D4": {"nom": "Heart Failure Prediction (UCI 519)", "supprimer_doublons": False,
           "probleme": AUCUN, "colonnes": "aucune",
           "methode": "nettoyage commun seul ; aucune valeur modifiee",
           "justification": "0 manquant, 0 doublon, 0 zero impossible. Source UCI et non Kaggle comme l'ecrit l'article."},
    "D5": {"nom": "Liver Disorders", "supprimer_doublons": True,
           "probleme": "4 doublons exacts", "colonnes": "toutes les colonnes",
           "methode": "doublons exacts supprimes (garde la 1re copie)",
           "justification": ("Peu de doublons (4) mais 6 colonnes continues : copies reelles probables. Cible stable. "
                             "Cible selector suit l'article (UCI declare drinks).")},
    "D6": {"nom": "Indian liver patient dataset", "supprimer_doublons": True,
           "probleme": "13 doublons exacts ; 4 manquants dans A/G Ratio (vraies cases vides)",
           "colonnes": "toutes les colonnes ; A/G Ratio",
           "methode": "doublons exacts supprimes (garde la 1re copie) ; manquants laisses visibles",
           "justification": "9 colonnes continues : copies reelles probables. Cible stable. Imputation en Phase 5."},
    "D7": {"nom": "COVID-19 Effect on Liver Cancer Prediction", "supprimer_doublons": False,
           "probleme": ("Encodage cp1252 (tiret long illisible en latin-1) ; 3894 manquants dont beaucoup semblent "
                        "non applicables : 5 colonnes vides pour une classe de Cancer, 5 colonnes surtout remplies "
                        "pour un mode de presentation (Surveillance ou Incidental) ; 3 colonnes de durees vides "
                        "dans les 3 groupes ; 1 ligne incoherente."),
           "colonnes": ("Etiology, Cirrhosis, HCC_TNM_Stage, HCC_BCLC_Stage, Surveillance_programme, ICC_TNM_Stage, "
                        "Mode_of_surveillance_detection, Months_from_last_surveillance, Surveillance_effectiveness, "
                        "Type_of_incidental_finding, Date_incident_surveillance_scan, Time_* , Bleed"),
           "methode": ("Lecture en cp1252, re-sauvegarde en UTF-8. Nettoyage commun sans effet (aucun espace ni '?'). "
                       "Aucune valeur modifiee, aucune ligne supprimee."),
           "justification": ("Les manquants non applicables ne doivent pas etre remplis par une moyenne ou un mode : "
                             "cela inventerait des stades ou des mesures. Le motif n'est pas parfait (exceptions), donc "
                             "pas de categorie 'Non applicable' en Phase 4. Phase 5 : valeur fixe + indicateur de manquant, "
                             "sans apprentissage. Attention aux 5 colonnes qui se vident selon la cible Cancer : "
                             "risque de fuite si on les garde comme variables.")},
    "D8": {"nom": "Early-stage diabetes risk prediction dataset", "supprimer_doublons": False,
           "probleme": "269 doublons exacts (52%) ; 16 colonnes texte a encoder",
           "colonnes": "toutes les colonnes (doublons)",
           "methode": "nettoyage commun seul ; doublons CONSERVES",
           "justification": ("Une seule colonne continue (age) : des patients differents peuvent repondre pareil a un "
                             "questionnaire oui/non. Pas de plafond net de repetition (1 a 16). Supprimer "
                             "desequilibrerait la cible (62%/38% -> 69%/31%). Risque : fuite entre train et test, "
                             "scores possiblement optimistes.")},
    "D9": {"nom": "Diabetes prediction with the KNN algorithm", "supprimer_doublons": False,
           "probleme": ("Zeros physiologiquement impossibles = manquants caches : Glucose 5, BloodPressure 35, "
                        "SkinThickness 227, Insulin 374 (49%), BMI 11. isnull() affichait 0 manquant."),
           "colonnes": "Glucose, BloodPressure, SkinThickness, Insulin, BMI",
           "methode": "Zeros remplaces par NaN dans ces 5 colonnes uniquement. Aucune ligne supprimee.",
           "justification": ("Un zero est impossible pour ces mesures chez un patient vivant (deduction medicale, non "
                             "confirmee par la documentation du fichier). Pregnancies (0 possible) et Outcome (cible) "
                             "non touches. Lignes conservees : Insulin a 49% de manquants, les supprimer detruirait la "
                             "moitie du dataset. Imputation reportee a la Phase 5 (apprise sur le train seulement).")},
    "D10": {"nom": "Diabetes Dataset 2019", "supprimer_doublons": True,
            "probleme": ("BPLevel ecrit de 6 facons (High/high, Low/low, espace) ; RegularMedicine 'o' (1 ligne) ; "
                         "Pdiabetes melange 0/yes/no ; espaces dans Diabetic ; 631 doublons exacts (apres corrections) ; "
                         "1 cible Diabetic vide ; Pregancies = 1 ou 2 chez 12 hommes (incoherent, cause inconnue)."),
            "colonnes": "BPLevel, RegularMedicine, Pdiabetes, Diabetic (espaces) ; toutes les colonnes (doublons)",
            "methode": ("strip() des textes ; BPLevel en minuscules ; RegularMedicine 'o' remplace par NaN ; "
                        "Pdiabetes '0' remplace par 'no' ; doublons exacts supprimes (garde la 1re copie)."),
            "justification": ("Les doublons ont un plafond net a 4 copies (160 profils exactement x4) : copie systematique "
                              "probable (inference, non prouvee). Supprimes pour eviter la fuite entre train et test. "
                              "L'article utilise 952 lignes : scores non directement comparables. "
                              "Pdiabetes '0' vaut 'non' (observe chez des femmes de 1 a 4 grossesses). "
                              "'o' mis en manquant car la faute de frappe n'est pas certaine. "
                              "Cible vide et incoherences de Pregancies laissees visibles ; imputation en Phase 5.")},
    "D11": {"nom": "Diabetic Retinopathy Debrecen Data Set", "supprimer_doublons": True,
            "probleme": "5 doublons exacts", "colonnes": "toutes les colonnes",
            "methode": "doublons exacts supprimes (garde la 1re copie)",
            "justification": "16 colonnes continues : une coincidence est quasi impossible, copies reelles. Cible stable."},
    "D12": {"nom": "Chronic Kidney Dataset", "supprimer_doublons": False,
            "probleme": ("Espaces/tabulations dans dm, cad, classification ; '?' (manquant cache) dans pcv, wc, rc ; "
                         "nombres lus comme texte"),
            "colonnes": "dm, cad, classification, pcv, wc, rc",
            "methode": "strip() des textes ; '?' remplace par NaN ; pd.to_numeric sur pcv, wc, rc",
            "justification": ("Erreurs de saisie corrigees sans rien supprimer. Manquants +3 car caches devenus visibles. "
                              "Imputation reportee a la Phase 5 (apprise sur le train seulement).")},
    "D13": {"nom": "Chronic Kidney Disease", "supprimer_doublons": False,
            "probleme": AUCUN, "colonnes": "aucune",
            "methode": "nettoyage commun seul ; aucune valeur modifiee",
            "justification": "0 manquant, 0 doublon. Fichier new_model.csv, peut-etre deja pretraite (a confirmer)."},
    "D14": {"nom": "Kidney Stone Dataset", "supprimer_doublons": False,
            "probleme": "colonne Unnamed: 0 = numero de ligne, correlee a 0.87 avec la cible",
            "colonnes": "Unnamed: 0",
            "methode": "nettoyage commun seul ; colonne conservee",
            "justification": ("Le fichier semble trie par classe : cette colonne permettrait de deviner la cible (fuite). "
                              "Decision de la retirer en Phase 5 (pas de suppression de colonne sans justification en "
                              "Phase 4). Tres petit dataset (90 lignes).")},
    "D15": {"nom": "Skin Cancer MNIST: HAM10000 (tableau des diagnostics)", "supprimer_doublons": False,
            "probleme": ("sex 'unknown' (57) ; localization 'unknown' (234) ; age vide (57) ; "
                         "7470 lesions uniques pour 10015 images"),
            "colonnes": "sex, localization, age",
            "methode": "'unknown' remplace par NaN ; aucune ligne supprimee ; images non touchees",
            "justification": ("'unknown' est une etiquette d'information absente. Les images d'une meme lesion ne sont "
                              "pas des doublons : separation train/test par lesion_id en Phase 5. Images traitees a part.")},
    "D16": {"nom": "Skin Cancer (Dermatology)", "supprimer_doublons": False,
            "probleme": "8 manquants dans age ; 1 age = 0 suspect", "colonnes": "age",
            "methode": "nettoyage commun seul ; aucune valeur modifiee",
            "justification": ("Manquants deja visibles. Age 0 : un seul patient, cause incertaine (code de manquant "
                              "possible), laisse tel quel. 6 classes.")},
}


# ---------- 4. Nettoyage d'un dataset, puis des 16 ----------
def nettoyer_dataset(dataset_id, df):
    """Commun, puis règle spécifique, puis suppression des doublons si décidée."""
    df = nettoyage_commun(df)
    regle = REGLES_SPECIFIQUES.get(dataset_id)       # None si pas de règle
    if regle is not None:
        df = regle(df)
    if DECISIONS[dataset_id]["supprimer_doublons"]:
        df = df.drop_duplicates(keep="first").reset_index(drop=True)
    return df


def lancer_nettoyage(dossier_sortie=DOSSIER_NETTOYE, chemin_rapport=CHEMIN_RAPPORT):
    """Nettoie les 16 datasets, sauvegarde les fichiers et écrit le rapport."""
    os.makedirs(dossier_sortie, exist_ok=True)
    os.makedirs(os.path.dirname(chemin_rapport), exist_ok=True)
    lignes = []
    for dataset_id, d in DECISIONS.items():
        ligne = {"Dataset ID": dataset_id, "Dataset Name": d["nom"],
                 "Problem Detected": d["probleme"], "Affected Columns": d["colonnes"],
                 "Cleaning Method": d["methode"], "Justification": d["justification"]}
        try:
            brut = charger(dataset_id)
            propre = nettoyer_dataset(dataset_id, brut)
            propre.to_csv(os.path.join(dossier_sortie, f"{dataset_id}_cleaned.csv"), index=False)
            ligne.update({
                "Number of Rows Before": len(brut), "Number of Rows After": len(propre),
                "Number of Missing Values Before": int(brut.isnull().sum().sum()),
                "Number of Missing Values After": int(propre.isnull().sum().sum()),
                "Cleaning Status": "Done"})
        except Exception as erreur:                  # une erreur n'arrête pas les autres
            ligne["Cleaning Status"] = "Error: " + str(erreur)[:80]
        lignes.append(ligne)
    rapport = pd.DataFrame(lignes)
    rapport.to_csv(chemin_rapport, index=False, encoding="utf-8-sig")
    return rapport
