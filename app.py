"""Interface pédagogique de prédiction de l’IRC."""
import hashlib
import io
import json

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.metrics import roc_curve
from sklearn.model_selection import train_test_split

from src.donnees import RACINE, COLONNES, NOMINALES, lire_ckd, normaliser
from src.modeles import GRAINE, NOMS, creer_modele, evaluer, probabilite_positive

LIBELLES = {
    "age": "Âge", "bp": "Pression artérielle", "sg": "Densité urinaire",
    "al": "Albumine", "su": "Sucre urinaire", "rbc": "Globules rouges (aspect)",
    "pc": "Cellules de pus", "pcc": "Amas de cellules de pus", "ba": "Bactéries",
    "bgr": "Glycémie aléatoire", "bu": "Urée sanguine", "sc": "Créatinine sérique",
    "sod": "Sodium", "pot": "Potassium", "hemo": "Hémoglobine",
    "pcv": "Volume globulaire", "wbcc": "Globules blancs", "rbcc": "Globules rouges",
    "htn": "Hypertension", "dm": "Diabète", "cad": "Maladie coronarienne",
    "appet": "Appétit", "pe": "Œdème des pieds", "ane": "Anémie",
}
TRAD = {"yes": "Oui", "no": "Non", "normal": "Normal", "abnormal": "Anormal",
        "present": "Présent", "notpresent": "Absent", "good": "Bon", "poor": "Faible",
        "ckd": "IRC", "notckd": "Sans IRC"}

st.set_page_config(page_title="Prédiction de l’IRC", page_icon="🩺", layout="wide")
st.title("Prédiction de l’insuffisance rénale chronique")
st.info("Outil pédagogique : les résultats ne remplacent pas un avis médical.")
st.header("1. Charger les données")
source = st.radio("Source des données", ["Jeu IRC fourni", "Importer un CSV"], horizontal=True)
try:
    if source == "Jeu IRC fourni":
        df = lire_ckd()
    else:
        fichier = st.file_uploader("Fichier CSV avec une ligne d’en-tête", type=["csv"])
        if fichier is None:
            st.stop()
        df = pd.read_csv(io.BytesIO(fichier.getvalue()), na_values=["?", ""])
        df.columns = df.columns.str.strip()
        if list(df.columns) == COLONNES:
            for c in NOMINALES:
                df[c] = df[c].map(lambda v: normaliser(v, c) if pd.notna(v) else None)
        if df.empty or df.shape[1] < 2 or df.columns.duplicated().any():
            raise ValueError("Le CSV doit contenir des colonnes distinctes et des observations.")
    st.write(f"{len(df)} observations · {len(df.columns)} colonnes")
    st.dataframe(df.head(), width="stretch")
    with st.expander("Valeurs manquantes par colonne"):
        st.dataframe(df.isna().sum().rename("Nombre"), width="stretch")
except Exception as e:
    st.error(f"Impossible de lire les données : {e}")
    st.stop()

st.header("2. Préparer et évaluer le modèle")
cible = st.selectbox("Variable cible", df.columns, index=list(df.columns).index("class") if "class" in df else 0)
if df[cible].isna().any():
    st.error("La cible contient des valeurs manquantes. Corrigez le fichier avant l’entraînement.")
    st.stop()
classes = sorted(df[cible].astype(str).unique().tolist())
if len(classes) != 2:
    st.error("La cible doit contenir exactement deux classes.")
    st.stop()
positif = st.selectbox("Classe positive", classes, index=classes.index("ckd") if "ckd" in classes else 1,
                       format_func=lambda x: TRAD.get(x, x))
negatif = next(c for c in classes if c != positif)
algo = st.selectbox("Algorithme", NOMS, index=2)
default_ok = source == "Jeu IRC fourni" and cible == "class" and positif == "ckd"
modes = ["Entraîner le modèle choisi"] + (["Charger le modèle retenu"] if default_ok else [])
mode = st.radio("Mode", modes, index=1 if default_ok else 0, horizontal=True)
if mode == "Charger le modèle retenu":
    st.caption("Le modèle sauvegardé est celui choisi lors de la comparaison des modèles.")
signature = hashlib.sha256(df.to_csv(index=False).encode()).hexdigest() + repr((cible, positif, algo, mode))
if st.session_state.get("signature") != signature:
    st.session_state.pop("session_modele", None)
    st.session_state["signature"] = signature

if st.button("Charger" if mode == "Charger le modèle retenu" else "Entraîner", type="primary"):
    try:
        X, y = df.drop(columns=cible), df[cible].astype(str)
        Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=.2, stratify=y, random_state=GRAINE)
        if mode == "Charger le modèle retenu":
            modele = joblib.load(RACINE / "models/modele_irc.joblib")
            nom = json.loads((RACINE / "results/resultats.json").read_text())["retenu"]
        else:
            modele, _ = creer_modele(algo, Xtr)
            with st.spinner("Entraînement en cours…"):
                modele.fit(Xtr, ytr)
            nom = algo
        mesures, yb, proba = evaluer(modele, Xte, yte, positif, negatif)
        st.session_state["session_modele"] = (modele, mesures, yb, proba, X, nom)
    except Exception as e:
        st.error(f"Impossible de préparer le modèle : {e}")

if "session_modele" not in st.session_state:
    st.stop()
modele, mesures, yb, proba, X, nom = st.session_state["session_modele"]
st.success(f"Modèle actif : {nom}")
a, b, c, d = st.columns(4)
a.metric("Exactitude", f"{mesures['exactitude']:.1%}")
b.metric("Sensibilité", f"{mesures['rappel']:.1%}")
c.metric("Spécificité", f"{mesures['specificite']:.1%}")
d.metric("AUC", f"{mesures['auc']:.3f}")
gauche, droite = st.columns(2)
with gauche:
    st.subheader("Matrice de confusion")
    st.dataframe(pd.DataFrame(mesures["matrice"], index=[f"Réel : {negatif}", f"Réel : {positif}"],
                              columns=[f"Prédit : {negatif}", f"Prédit : {positif}"]))
    st.subheader("Rapport de classification")
    rapport = pd.DataFrame([mesures["rapport"][str(negatif)], mesures["rapport"][str(positif)]],
                           index=[TRAD.get(negatif, negatif), TRAD.get(positif, positif)])
    rapport = rapport.rename(columns={"precision": "Précision", "recall": "Rappel",
                                      "f1-score": "F1", "support": "Effectif"})
    st.dataframe(rapport, width="stretch")
with droite:
    fpr, tpr, _ = roc_curve(yb, proba)
    fig, ax = plt.subplots(figsize=(5, 4))
    ax.plot(fpr, tpr, label=f"AUC = {mesures['auc']:.3f}")
    ax.plot([0, 1], [0, 1], "--", color="gray")
    ax.set(xlabel="Taux de faux positifs", ylabel="Sensibilité", title="Courbe ROC")
    ax.legend()
    st.pyplot(fig)
    plt.close(fig)

st.header("3. Saisir un nouveau patient")
ex1, ex2 = st.columns(2)
exemple = None
if ex1.button("Exemple positif"):
    exemple = positif
if ex2.button("Exemple négatif"):
    exemple = negatif
if exemple is not None:
    # Compléter les exemples pour que chaque champ du formulaire ait une valeur.
    complet = X.copy()
    for col in complet:
        serie = complet[col].dropna()
        if len(serie):
            valeur = serie.median() if pd.api.types.is_numeric_dtype(complet[col]) else serie.mode().iloc[0]
            complet[col] = complet[col].fillna(valeur)
    choix = np.flatnonzero(modele.predict(complet) == exemple)
    if len(choix):
        ligne = complet.iloc[int(choix[0])]
        for col in X:
            if pd.api.types.is_numeric_dtype(X[col]):
                st.session_state[f"num_{col}"] = float(ligne[col])
            elif pd.notna(ligne[col]):
                st.session_state[f"cat_{col}"] = str(ligne[col])
    else:
        st.warning("Aucun exemple disponible pour cette prédiction.")
with st.form("patient"):
    valeurs = {}
    colonnes_ui = st.columns(3)
    for i, col in enumerate(X.columns):
        zone = colonnes_ui[i % 3]
        libelle = LIBELLES.get(col, col)
        if pd.api.types.is_numeric_dtype(X[col]):
            serie = X[col].dropna()
            valeur = float(serie.median()) if len(serie) else 0.0
            valeurs[col] = zone.number_input(libelle, value=valeur, key=f"num_{col}")
        else:
            options = sorted(X[col].dropna().astype(str).unique().tolist())
            if not options:
                valeurs[col] = None
                zone.write(f"{libelle} : valeur manquante")
            else:
                valeurs[col] = zone.selectbox(libelle, options, format_func=lambda v: TRAD.get(v, v),
                                               key=f"cat_{col}")
    predire = st.form_submit_button("Prédire", type="primary")
if predire:
    try:
        patient = pd.DataFrame([valeurs], columns=X.columns)
        prediction = modele.predict(patient)[0]
        p = float(probabilite_positive(modele, patient, positif)[0])
        if prediction == positif:
            st.error(f"🔴 POSITIF — probabilité de la classe positive : {p:.1%}")
        else:
            st.success(f"🟢 NÉGATIF — probabilité de la classe positive : {p:.1%}")
    except Exception as e:
        st.error(f"Prédiction impossible : {e}")
