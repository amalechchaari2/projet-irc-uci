"""Lecture contrôlée des données fournies et préparation du schéma."""
import csv
from pathlib import Path

import pandas as pd

RACINE = Path(__file__).resolve().parents[1]
ARFF = RACINE / "data/original/Chronic_Kidney_Disease/chronic_kidney_disease.arff"
UCI = RACINE / "data/original/uci_data.csv"
CSV_PROPRE = RACINE / "data/processed/ckd.csv"
COLONNES = "age bp sg al su rbc pc pcc ba bgr bu sc sod pot hemo pcv wbcc rbcc htn dm cad appet pe ane class".split()
NUMERIQUES = "age bp bgr bu sc sod pot hemo pcv wbcc rbcc".split()
NOMINALES = [c for c in COLONNES if c not in NUMERIQUES + ["class"]]
MODALITES = {
    "sg": {"1.005", "1.010", "1.015", "1.020", "1.025"},
    "al": set("012345"), "su": set("012345"),
    "rbc": {"normal", "abnormal"}, "pc": {"normal", "abnormal"},
    "pcc": {"present", "notpresent"}, "ba": {"present", "notpresent"},
    "htn": {"yes", "no"}, "dm": {"yes", "no"}, "cad": {"yes", "no"},
    "appet": {"good", "poor"}, "pe": {"yes", "no"}, "ane": {"yes", "no"},
    "class": {"ckd", "notckd"},
}


def normaliser(valeur, colonne):
    """Harmonise les écritures sans imputer les valeurs manquantes."""
    v = str(valeur).strip().lower()
    if v in {"", "?", "nan", "none"}:
        return None
    if colonne in NUMERIQUES:
        return float(v)
    if colonne == "sg":
        return f"{float(v):.3f}"
    if colonne in {"al", "su"}:
        return str(int(float(v)))
    return v


def preparer_fichier():
    """Corrige uniquement les trois anomalies vérifiées avec le CSV officiel UCI."""
    texte = ARFF.read_text(encoding="utf-8")
    lignes = [l.strip() for l in texte.split("@data", 1)[1].splitlines()
              if l.strip() and not l.lstrip().startswith("%")]
    with UCI.open(encoding="utf-8-sig", newline="") as f:
        reference = list(csv.reader(f))
    if reference[0] != COLONNES or len(lignes) != 400 or len(reference) != 401:
        raise ValueError("Schéma ou nombre de lignes inattendu.")
    lignes_propres = []
    for numero, ligne in enumerate(lignes, 1):
        champs = [v.strip() for v in next(csv.reader([ligne]))]
        if numero in (70, 73):
            if len(champs) != 26 or champs[-1] != "":
                raise ValueError(f"Anomalie inattendue à la ligne {numero}.")
            champs.pop()
        elif numero == 370:
            if len(champs) != 26 or champs[19] != "" or champs[-1] != "notckd":
                raise ValueError("La ligne 370 ne correspond plus à l’anomalie connue.")
            champs.pop(19)
        if len(champs) != 25:
            raise ValueError(f"Nombre de champs incorrect à la ligne {numero}.")
        valeurs = [normaliser(v, c) for v, c in zip(champs, COLONNES)]
        attendu = [normaliser(v, c) for v, c in zip(reference[numero], COLONNES)]
        if valeurs != attendu:
            raise ValueError(f"Écart avec la référence UCI à la ligne {numero}.")
        for c, v in zip(COLONNES, valeurs):
            if v is not None and c in MODALITES and v not in MODALITES[c]:
                raise ValueError(f"Modalité inconnue : {c}, ligne {numero}.")
        lignes_propres.append(valeurs)
    df = pd.DataFrame(lignes_propres, columns=COLONNES)
    if df["class"].value_counts().to_dict() != {"ckd": 250, "notckd": 150}:
        raise ValueError("Répartition de la cible inattendue.")
    CSV_PROPRE.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(CSV_PROPRE, index=False)
    return df


def lire_ckd():
    df = pd.read_csv(CSV_PROPRE)
    for c in NOMINALES:
        df[c] = df[c].map(lambda v: normaliser(v, c) if pd.notna(v) else None)
    return df
