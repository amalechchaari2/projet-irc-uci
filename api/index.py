"""Interface HTTP pour Vercel et serveur WSGI local."""
import base64
import io
import json
import sys
from email.parser import BytesParser
from email.policy import default
from functools import lru_cache
from html import escape
from pathlib import Path
from urllib.parse import parse_qs

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import joblib
import pandas as pd
from sklearn.model_selection import train_test_split
from src.donnees import lire_ckd
from src.modeles import GRAINE, NOMS, creer_modele, evaluer, probabilite_positive

LABELS = {
    "age": "Âge", "bp": "Pression artérielle", "sg": "Densité urinaire",
    "al": "Albumine", "su": "Sucre urinaire", "rbc": "Globules rouges (aspect)",
    "pc": "Cellules de pus", "pcc": "Amas de cellules de pus", "ba": "Bactéries",
    "bgr": "Glycémie aléatoire", "bu": "Urée sanguine", "sc": "Créatinine sérique",
    "sod": "Sodium", "pot": "Potassium", "hemo": "Hémoglobine",
    "pcv": "Volume globulaire", "wbcc": "Globules blancs", "rbcc": "Globules rouges",
    "htn": "Hypertension", "dm": "Diabète", "cad": "Maladie coronarienne",
    "appet": "Appétit", "pe": "Œdème des pieds", "ane": "Anémie"
}
TR = {"ckd": "IRC", "notckd": "Sans IRC", "yes": "Oui", "no": "Non",
      "normal": "Normal", "abnormal": "Anormal", "present": "Présent",
      "notpresent": "Absent", "good": "Bon", "poor": "Faible"}


def esc(value):
    return escape(str(value), quote=True)


def options(values, selected):
    return "".join(f'<option value="{esc(v)}" {"selected" if str(v) == str(selected) else ""}>{esc(TR.get(str(v), v))}</option>' for v in values)


@lru_cache(maxsize=4)
def modele_defaut(algorithme, sauvegarde):
    return entrainer(lire_ckd(), "class", "ckd", algorithme, sauvegarde)


def entrainer(df, cible, positif, algo, sauvegarde=False):
    if cible not in df or df[cible].isna().any():
        raise ValueError("La cible contient des valeurs manquantes.")
    y = df[cible].astype(str)
    classes = sorted(y.unique())
    if len(classes) != 2 or positif not in classes:
        raise ValueError("La cible doit contenir deux classes et une classe positive valide.")
    negatif = next(c for c in classes if c != positif)
    X = df.drop(columns=cible)
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=.2, stratify=y, random_state=GRAINE)
    if sauvegarde and cible == "class" and positif == "ckd":
        modele = joblib.load(ROOT / "models/modele_irc.joblib")
    else:
        modele, _ = creer_modele(algo, Xtr)
        modele.fit(Xtr, ytr)
    mesures, _, _ = evaluer(modele, Xte, yte, positif, negatif)
    return modele, mesures, X


def page(environ):
    fields = {}
    csv_data = b""
    if environ.get("REQUEST_METHOD") == "POST":
        length = int(environ.get("CONTENT_LENGTH") or 0)
        if length > 1500000:
            raise ValueError("Fichier trop volumineux (1 Mo maximum).")
        body = environ["wsgi.input"].read(length)
        ct = environ.get("CONTENT_TYPE", "")
        if ct.startswith("multipart/form-data"):
            msg = BytesParser(policy=default).parsebytes(("Content-Type: " + ct + "\r\nMIME-Version: 1.0\r\n\r\n").encode() + body)
            for part in msg.iter_parts():
                name = part.get_param("name", header="content-disposition")
                data = part.get_payload(decode=True) or b""
                if name == "fichier":
                    csv_data = data
                else:
                    fields[name] = data.decode("utf-8")
        else:
            fields = {k: v[-1] for k, v in parse_qs(body.decode()).items()}
    if fields.get("csv"):
        csv_data = base64.b64decode(fields["csv"], validate=True)
    if len(csv_data) > 1000000:
        raise ValueError("Fichier trop volumineux (1 Mo maximum).")
    df = pd.read_csv(io.BytesIO(csv_data), na_values=["?", ""]) if csv_data else lire_ckd()
    df.columns = df.columns.str.strip()
    if df.empty or len(df.columns) < 2 or df.columns.duplicated().any() or len(df) > 5000:
        raise ValueError("Le CSV doit avoir des colonnes distinctes et au maximum 5 000 lignes.")
    cible = fields.get("cible", "class" if "class" in df else str(df.columns[0]))
    if cible not in df:
        cible = str(df.columns[0])
    classes = sorted(df[cible].dropna().astype(str).unique().tolist())
    positif = fields.get("positif", "ckd" if "ckd" in classes else (classes[-1] if classes else ""))
    if positif not in classes:
        positif = classes[-1] if classes else ""
    algo = fields.get("algo", "SVM")
    if algo not in NOMS:
        algo = "SVM"
    mode = fields.get("mode", "sauvegarde" if not csv_data else "entrainer")
    if csv_data or cible != "class" or positif != "ckd":
        mode = "entrainer"
    hidden = f'<input type="hidden" name="csv" value="{base64.b64encode(csv_data).decode()}">' if csv_data else ""
    rows = "".join("<tr>" + "".join(f"<td>{esc(v) if pd.notna(v) else '—'}</td>" for v in row) + "</tr>" for row in df.head().itertuples(index=False, name=None))
    html = """<!doctype html><html lang="fr"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
    <title>Prédiction de l’IRC</title><style>
    *{box-sizing:border-box}body{margin:0;background:#f2f6f7;color:#18333c;font:16px system-ui,sans-serif}main{max-width:1150px;margin:auto;padding:24px}
    h1{font-size:clamp(28px,4vw,44px);letter-spacing:-.04em;margin:8px 0}h2{margin-top:0}section{background:white;border:1px solid #d8e4e6;border-radius:14px;padding:22px;margin:18px 0}
    .note{background:#e0f2f0;border-radius:8px;padding:12px}.scroll{overflow:auto}table{border-collapse:collapse;font-size:13px;white-space:nowrap}td,th{border:1px solid #d8e4e6;padding:7px;text-align:left}
    label{display:block;font-weight:600;margin:10px 0 4px}input,select,button{font:inherit;border:1px solid #b7c9cd;border-radius:7px;padding:9px;max-width:100%}button{background:#126e70;color:white;border:0;cursor:pointer;margin-top:14px}
    .grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(175px,1fr));gap:12px}.grid input,.grid select{width:100%}.metric{background:#eef5f5;padding:12px;border-radius:8px}.error{color:#a12424}
    </style><main><h1>Prédiction de l’insuffisance rénale chronique</h1><p class="note">Outil pédagogique. Les résultats ne remplacent pas un avis médical. N’importez aucune donnée personnelle.</p>"""
    html += '<section><h2>1. Charger les données</h2><form method="post" enctype="multipart/form-data"><label>Importer un CSV facultatif</label><input type="file" name="fichier" accept=".csv"><button>Afficher le fichier</button></form>'
    if csv_data:
        html += '<p>CSV importé. Rechargez la page pour revenir au jeu fourni.</p>'
    html += f'<p>{len(df)} observations · {len(df.columns)} colonnes · aperçu des 5 premières lignes</p><div class="scroll"><table><tr>' + "".join(f"<th>{esc(c)}</th>" for c in df.columns) + f"</tr>{rows}</table></div></section>"
    html += f'<section><h2>2. Préparer et évaluer le modèle</h2><form method="post">{hidden}<div class="grid"><div><label>Variable cible</label><select name="cible">{options(df.columns, cible)}</select></div><div><label>Classe positive</label><select name="positif">{options(classes, positif)}</select></div><div><label>Algorithme</label><select name="algo">{options(NOMS, algo)}</select></div>'
    if not csv_data and cible == "class" and positif == "ckd":
        html += f'<div><label>Mode</label><select name="mode">{options(["sauvegarde", "entrainer"], mode).replace(">sauvegarde<", ">Charger le modèle retenu<").replace(">entrainer<", ">Entraîner le modèle choisi<")}</select></div>'
    html += '</div><button name="action" value="evaluer">Évaluer le modèle</button></form></section>'
    if fields.get("action") in {"evaluer", "predire"}:
        if csv_data:
            model, m, X = entrainer(df, cible, positif, algo, False)
        else:
            model, m, X = modele_defaut(algo, mode == "sauvegarde") if cible == "class" and positif == "ckd" else entrainer(df, cible, positif, algo)
        html += '<section><h2>Résultats sur le jeu de test</h2><div class="grid">'
        for label, val in [("Exactitude", f'{m["exactitude"]:.1%}'), ("Sensibilité", f'{m["rappel"]:.1%}'), ("Spécificité", f'{m["specificite"]:.1%}'), ("AUC", f'{m["auc"]:.3f}'), ("F1", f'{m["f1"]:.3f}')]:
            html += f'<div class="metric">{label}<br><strong>{val}</strong></div>'
        html += '</div><h3>Matrice de confusion</h3><table><tr><th></th><th>Prédit négatif</th><th>Prédit positif</th></tr>'
        for label, row in zip(["Réel négatif", "Réel positif"], m["matrice"]):
            html += f'<tr><th>{label}</th>' + "".join(f"<td>{n}</td>" for n in row) + "</tr>"
        html += '</table></section>'
        html += f'<section><h2>3. Saisir un nouveau patient</h2><form method="post">{hidden}'
        for key, val in [("cible", cible), ("positif", positif), ("algo", algo), ("mode", mode)]:
            html += f'<input type="hidden" name="{key}" value="{esc(val)}">'
        html += '<div class="grid">'
        patient = {}
        for col in X:
            series = X[col].dropna()
            html += f'<div><label>{esc(LABELS.get(col, col))}</label>'
            if pd.api.types.is_numeric_dtype(X[col]):
                v = fields.get("v_" + col, str(float(series.median()) if len(series) else 0))
                patient[col] = float(v)
                html += f'<input type="number" step="any" name="v_{esc(col)}" value="{esc(v)}" required>'
            else:
                choices = sorted(series.astype(str).unique().tolist()) or ["unknown"]
                v = fields.get("v_" + col, choices[0])
                patient[col] = v
                html += f'<select name="v_{esc(col)}">{options(choices, v)}</select>'
            html += '</div>'
        html += '</div><button name="action" value="predire">Prédire</button></form>'
        if fields.get("action") == "predire":
            frame = pd.DataFrame([patient], columns=X.columns)
            prediction = model.predict(frame)[0]
            proba = float(probabilite_positive(model, frame, positif)[0])
            html += f'<p class="note">Prédiction {esc(TR.get(prediction, prediction))} · probabilité de la classe positive {proba:.1%}</p>'
        html += '</section>'
    return html + '</main></html>'


def app(environ, start_response):
    try:
        content = page(environ)
        status = "200 OK"
    except Exception as exc:
        content = f'<!doctype html><html lang="fr"><meta charset="utf-8"><p class="error">Erreur : {esc(exc)}</p><a href="/">Retour</a></html>'
        status = "400 Bad Request"
    data = content.encode("utf-8")
    start_response(status, [("Content-Type", "text/html; charset=utf-8"), ("Content-Length", str(len(data))), ("Cache-Control", "no-store")])
    return [data]


if __name__ == "__main__":
    from wsgiref.simple_server import make_server
    with make_server("127.0.0.1", 8080, app) as server:
        print("http://127.0.0.1:8080")
        server.serve_forever()
