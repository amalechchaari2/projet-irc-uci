"""Explore les données, règle les modèles sur l’apprentissage et évalue le test."""
import json
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import joblib
from sklearn.metrics import make_scorer, recall_score, f1_score, roc_curve, confusion_matrix
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.dummy import DummyClassifier
from src.donnees import RACINE, NUMERIQUES, preparer_fichier, lire_ckd
from src.modeles import GRAINE, POSITIF, NEGATIF, NOMS, creer_modele, evaluer, pretraitement
from sklearn.pipeline import Pipeline

FIG = RACINE / "results/figures"
RES = RACINE / "results"
FIG.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({"figure.dpi": 140, "axes.spines.top": False, "axes.spines.right": False,
                     "font.size": 10})


def sauvegarder_fig(nom):
    plt.tight_layout()
    plt.savefig(FIG / nom, bbox_inches="tight")
    plt.close()


def explorer(df):
    cible = df["class"].value_counts().reindex([POSITIF, NEGATIF])
    manque = df.isna().sum().sort_values(ascending=False)
    manque.to_csv(RES / "valeurs_manquantes.csv", header=["nombre"])
    df.describe(include="all").to_csv(RES / "description.csv")
    plt.figure(figsize=(6, 3.5))
    plt.bar(["IRC", "Sans IRC"], cible.values, color=["#bf463d", "#247b78"])
    plt.ylabel("Nombre de patients")
    plt.title("Répartition des classes")
    sauvegarder_fig("classes.png")
    plt.figure(figsize=(8, 5))
    manque.sort_values().plot.barh(color="#337b91")
    plt.xlabel("Nombre de valeurs manquantes")
    plt.title("Valeurs manquantes par variable")
    sauvegarder_fig("manquants.png")
    plt.figure(figsize=(7, 4))
    for classe, couleur, nom in [(POSITIF, "#bf463d", "IRC"), (NEGATIF, "#247b78", "Sans IRC")]:
        plt.hist(df.loc[df["class"] == classe, "sc"].dropna(), bins=22, alpha=.6,
                 color=couleur, label=nom)
    plt.xlabel("Créatinine sérique (mg/dL)")
    plt.ylabel("Nombre de patients")
    plt.title("Distribution de la créatinine sérique")
    plt.legend()
    sauvegarder_fig("creatinine.png")
    corr = df[NUMERIQUES].corr()
    plt.figure(figsize=(8, 6.5))
    plt.imshow(corr, cmap="RdBu_r", vmin=-1, vmax=1)
    plt.xticks(range(len(corr)), corr.columns, rotation=45, ha="right")
    plt.yticks(range(len(corr)), corr.index)
    plt.colorbar(label="Corrélation de Pearson")
    plt.title("Corrélations des mesures numériques")
    sauvegarder_fig("correlations.png")
    return {"lignes": len(df), "variables": len(df.columns)-1, "classes": cible.to_dict(),
            "doublons": int(df.duplicated().sum()), "manquants": manque.to_dict()}


def main():
    preparer_fichier()
    df = lire_ckd()
    exploration = explorer(df)
    X, y = df.drop(columns="class"), df["class"]
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=.2, random_state=GRAINE, stratify=y)
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=GRAINE)
    scoring = {"f1": make_scorer(f1_score, pos_label=POSITIF, zero_division=0),
               "rappel": make_scorer(recall_score, pos_label=POSITIF, zero_division=0)}
    recherches = {}
    for nom in NOMS:
        pipeline, grille = creer_modele(nom, Xtr)
        recherche = GridSearchCV(pipeline, grille, scoring=scoring, refit="f1",
                                 cv=cv, n_jobs=1, error_score="raise")
        recherche.fit(Xtr, ytr)
        i = recherche.best_index_
        recherches[nom] = (recherche, {
            "parametres": recherche.best_params_,
            "cv_f1": float(recherche.cv_results_["mean_test_f1"][i]),
            "cv_f1_ecart": float(recherche.cv_results_["std_test_f1"][i]),
            "cv_rappel": float(recherche.cv_results_["mean_test_rappel"][i]),
        })
        print(nom, recherches[nom][1], flush=True)
    meilleur_f1 = max(info["cv_f1"] for _, info in recherches.values())
    candidats = [nom for nom, (_, info) in recherches.items() if info["cv_f1"] >= meilleur_f1 - .02]
    retenu = max(candidats, key=lambda n: (recherches[n][1]["cv_rappel"], recherches[n][1]["cv_f1"]))
    # Le choix est fixé avant de consulter les résultats du test.
    resultats = {}
    plt.figure(figsize=(6, 5))
    for nom, (recherche, info) in recherches.items():
        modele = recherche.best_estimator_
        mesures, yb, proba = evaluer(modele, Xte, yte, POSITIF, NEGATIF)
        resultats[nom] = {**info, "test": mesures}
        fpr, tpr, _ = roc_curve(yb, proba)
        plt.plot(fpr, tpr, label=f"{nom} (AUC {mesures['auc']:.3f})")
    plt.plot([0, 1], [0, 1], "--", color="gray")
    plt.xlabel("Taux de faux positifs")
    plt.ylabel("Sensibilité")
    plt.title("Courbes ROC sur le jeu de test")
    plt.legend(loc="lower right")
    sauvegarder_fig("roc.png")
    modele = recherches[retenu][0].best_estimator_
    joblib.dump(modele, RACINE / "models/modele_irc.joblib")
    cm = np.array(resultats[retenu]["test"]["matrice"])
    plt.figure(figsize=(5, 4))
    plt.imshow(cm, cmap="Blues")
    plt.xticks([0, 1], ["Sans IRC", "IRC"])
    plt.yticks([0, 1], ["Sans IRC", "IRC"])
    for i in range(2):
        for j in range(2):
            plt.text(j, i, str(cm[i, j]), ha="center", va="center",
                     color="white" if cm[i, j] > cm.max()/2 else "black")
    plt.xlabel("Classe prédite")
    plt.ylabel("Classe réelle")
    plt.title(f"Matrice de confusion : {retenu}")
    sauvegarder_fig("confusion.png")
    base = Pipeline([("prep", pretraitement(Xtr)), ("clf", DummyClassifier(strategy="most_frequent"))])
    base.fit(Xtr, ytr)
    mesures_base, _, _ = evaluer(base, Xte, yte, POSITIF, NEGATIF)
    sortie = {"exploration": exploration, "retenu": retenu, "modeles": resultats,
              "reference": mesures_base, "apprentissage": len(Xtr), "test": len(Xte),
              "variables": list(X.columns), "graine": GRAINE}
    (RES / "resultats.json").write_text(json.dumps(sortie, ensure_ascii=False, indent=2), encoding="utf-8")
    tableau = []
    for nom, info in resultats.items():
        tableau.append({"Modèle": nom, "F1 CV": info["cv_f1"], "Rappel CV": info["cv_rappel"],
                        **{k: info["test"][k] for k in ["exactitude", "precision", "rappel", "specificite", "f1", "auc"]}})
    pd.DataFrame(tableau).to_csv(RES / "comparaison.csv", index=False)
    print("Modèle retenu :", retenu)
    print(pd.DataFrame(tableau).to_string(index=False))


if __name__ == "__main__":
    main()
