"""Prétraitement, modèles et indicateurs communs au script et à l’application."""
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score, precision_score,
                             recall_score, roc_auc_score, classification_report)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import SVC
from sklearn.calibration import CalibratedClassifierCV
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier

GRAINE = 42
POSITIF = "ckd"
NEGATIF = "notckd"
NOMS = ["Arbre de décision", "Forêt aléatoire", "SVM"]


def pretraitement(X):
    num = list(X.select_dtypes(include="number").columns)
    cat = [c for c in X.columns if c not in num]
    blocs = []
    if num:
        blocs.append(("num", Pipeline([("imputation", SimpleImputer(strategy="median", keep_empty_features=True)),
                                        ("echelle", StandardScaler())]), num))
    if cat:
        blocs.append(("cat", Pipeline([("imputation", SimpleImputer(strategy="most_frequent", keep_empty_features=True)),
                                        ("encodage", OneHotEncoder(handle_unknown="ignore"))]), cat))
    return ColumnTransformer(blocs)


def creer_modele(nom, X):
    if nom == NOMS[0]:
        clf = DecisionTreeClassifier(random_state=GRAINE)
        grille = {"clf__max_depth": [2, 4, 6, None], "clf__min_samples_leaf": [1, 3]}
    elif nom == NOMS[1]:
        clf = RandomForestClassifier(random_state=GRAINE, n_jobs=1)
        grille = {"clf__n_estimators": [100, 250], "clf__max_depth": [4, None]}
    elif nom == NOMS[2]:
        clf = CalibratedClassifierCV(SVC(random_state=GRAINE), cv=3, ensemble=False)
        grille = {"clf__estimator__C": [0.1, 1, 10], "clf__estimator__gamma": ["scale", "auto"]}
    else:
        raise ValueError("Algorithme inconnu.")
    return Pipeline([("prep", pretraitement(X)), ("clf", clf)]), grille


def probabilite_positive(modele, X, positif):
    classes = list(modele.classes_)
    if positif not in classes:
        raise ValueError("Classe positive absente du modèle.")
    return modele.predict_proba(X)[:, classes.index(positif)]


def evaluer(modele, X, y, positif, negatif):
    pred = modele.predict(X)
    proba = probabilite_positive(modele, X, positif)
    cm = confusion_matrix(y, pred, labels=[negatif, positif])
    tn, fp, fn, tp = cm.ravel()
    yb = (np.asarray(y) == positif).astype(int)
    return {
        "exactitude": float(accuracy_score(y, pred)),
        "precision": float(precision_score(y, pred, pos_label=positif, zero_division=0)),
        "rappel": float(recall_score(y, pred, pos_label=positif, zero_division=0)),
        "specificite": float(tn / (tn + fp)) if tn + fp else 0.0,
        "f1": float(f1_score(y, pred, pos_label=positif, zero_division=0)),
        "auc": float(roc_auc_score(yb, proba)),
        "matrice": cm.tolist(),
        "rapport": classification_report(y, pred, labels=[negatif, positif],
                                          target_names=[str(negatif), str(positif)],
                                          output_dict=True, zero_division=0),
    }, yb, proba
