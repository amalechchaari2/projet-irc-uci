"""Produit le rapport français à partir des résultats enregistrés."""
import json
from pathlib import Path
from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT, WD_CELL_VERTICAL_ALIGNMENT
from docx.opc.constants import RELATIONSHIP_TYPE as RT
from docx.shared import Cm, Pt, RGBColor
from docx.oxml import OxmlElement
from docx.oxml.ns import qn

R = Path(__file__).resolve().parents[1]
F = R / "results/figures"
D = json.loads((R / "results/resultats.json").read_text())
doc = Document()
section = doc.sections[0]
section.page_width, section.page_height = Cm(21), Cm(29.7)
section.top_margin, section.bottom_margin = Cm(2.1), Cm(2)
section.left_margin, section.right_margin = Cm(2.3), Cm(2.3)
section.different_first_page_header_footer = True
normal = doc.styles["Normal"]
normal.font.name = "Times New Roman"
normal.font.size = Pt(12)
normal.font.color.rgb = RGBColor.from_string("222222")
normal.paragraph_format.space_after = Pt(8)
normal.paragraph_format.line_spacing = 1.15
for nom in ["Title", "Heading 1", "Heading 2"]:
    doc.styles[nom].font.name = "Times New Roman"
    doc.styles[nom].font.color.rgb = RGBColor.from_string("222222")
doc.styles["Heading 1"].font.size = Pt(19)
doc.styles["Heading 1"].paragraph_format.space_after = Pt(14)
doc.styles["Heading 2"].font.size = Pt(14)
doc.styles["Heading 2"].paragraph_format.space_before = Pt(10)
doc.styles["Caption"].font.name = "Times New Roman"
doc.styles["Caption"].font.size = Pt(10)
doc.styles["Caption"].font.italic = True
doc.styles["Caption"].font.color.rgb = RGBColor.from_string("444444")

def shade(cell, fill):
    sh = OxmlElement("w:shd")
    sh.set(qn("w:fill"), fill)
    cell._tc.get_or_add_tcPr().append(sh)

def link(par, url):
    rid = par.part.relate_to(url, RT.HYPERLINK, is_external=True)
    h = OxmlElement("w:hyperlink")
    h.set(qn("r:id"), rid)
    r = OxmlElement("w:r")
    pr = OxmlElement("w:rPr")
    for tag, val in [("color", "245B43"), ("u", "single")]:
        el = OxmlElement("w:" + tag)
        el.set(qn("w:val"), val)
        pr.append(el)
    r.append(pr)
    t = OxmlElement("w:t")
    t.text = url
    r.append(t)
    h.append(r)
    par._p.append(h)

header = section.header.paragraphs[0]
header.text = "Mini-projet d’intelligence artificielle"
header.style = doc.styles["Caption"]
footer = section.footer.paragraphs[0]
footer.alignment = WD_ALIGN_PARAGRAPH.RIGHT
footer.style = doc.styles["Caption"]
footer.add_run("Page ")
champ = OxmlElement("w:fldSimple")
champ.set(qn("w:instr"), "PAGE")
footer._p.append(champ)

def p(t):
    doc.add_paragraph(t)

def titre(t, premier=False):
    if not premier:
        doc.add_page_break()
    doc.add_heading(t, 1)

def sous(t):
    doc.add_heading(t, 2)

def image(nom, largeur, legende):
    par_image = doc.add_paragraph()
    par_image.alignment = WD_ALIGN_PARAGRAPH.CENTER
    par_image.paragraph_format.space_after = Pt(2)
    par_image.add_run().add_picture(str(F / nom), width=Cm(largeur))
    par = doc.add_paragraph(legende, style="Caption")
    par.alignment = WD_ALIGN_PARAGRAPH.CENTER

def tableau(entetes, lignes):
    tab = doc.add_table(rows=1, cols=len(entetes))
    tab.style = "Table Grid"
    tab.alignment = WD_TABLE_ALIGNMENT.CENTER
    for cell, t in zip(tab.rows[0].cells, entetes):
        cell.text = str(t)
    for ligne in lignes:
        for cell, t in zip(tab.add_row().cells, ligne):
            cell.text = str(t)
    for i, row in enumerate(tab.rows):
        for cell in row.cells:
            cell.vertical_alignment = WD_CELL_VERTICAL_ALIGNMENT.CENTER
            if i == 0:
                shade(cell, "EDEFEF")
            for para in cell.paragraphs:
                para.paragraph_format.space_after = Pt(2)
                para.paragraph_format.space_before = Pt(2)
                for run in para.runs:
                    run.font.size = Pt(10.5)
                    run.font.bold = i == 0

def pct(x):
    return f"{100*x:.1f} %".replace(".", ",")

def centre(t, taille=12, gras=False, avant=0):
    par = doc.add_paragraph()
    par.alignment = WD_ALIGN_PARAGRAPH.CENTER
    par.paragraph_format.space_before = Pt(avant)
    run = par.add_run(t)
    run.font.size = Pt(taille)
    run.bold = gras
    return par

# Page de garde
par = doc.add_paragraph()
par.alignment = WD_ALIGN_PARAGRAPH.CENTER
par.paragraph_format.space_before = Pt(15)
par.add_run().add_picture(str(R / "report/assets/UM6SSlogo.png"), width=Cm(12))
centre("Licence Informatique décisionnelle en santé digitale", 13, avant=24)
centre("Mini-projet d’intelligence artificielle", 14, avant=48)
centre("Prédiction de l’insuffisance rénale chronique", 24, True, 12)
centre("Étude du jeu de données UCI", 14, avant=4)
centre("Réalisé par", 12, avant=42)
centre("Amal Ech-Chaari\nWissal Sendoussi", 15, True)
centre("3e année de licence", 12, avant=18)
centre("Année universitaire 2026–2027", 12)
par = centre("Dépôt du projet\n", 11, avant=20)
link(par, "https://github.com/amalechchaari2/projet-irc-uci")

# 2
titre("Résumé et organisation du rapport")
p("Nous avons réalisé une application pédagogique qui classe les observations selon la présence ou l’absence d’insuffisance rénale chronique (IRC). Nous utilisons les 400 observations du jeu UCI et comparons un arbre de décision, une forêt aléatoire et un SVM calibré. Les transformations sont intégrées aux pipelines pour éviter que les données de test influencent l’apprentissage.")
m = D["modeles"][D["retenu"]]["test"]
p(f"Le modèle retenu par validation croisée est le {D['retenu']}. Sur les 80 observations de test, son exactitude est de {pct(m['exactitude'])}, sa sensibilité de {pct(m['rappel'])} et sa spécificité de {pct(m['specificite'])}. Ces résultats restent propres à cet échantillon.")
sous("Parcours du rapport")
p("Nous présentons d’abord les données et les corrections apportées au fichier. Nous décrivons ensuite l’apprentissage et les résultats, avant de montrer l’utilisation de l’application et ses limites.")
sous("Repères")
tableau(["Thème", "Pages"], [("Problème et données", "3 à 8"), ("Méthode et indicateurs", "9 à 12"),
                             ("Résultats et choix", "13 à 14"), ("Application et démonstration", "15 à 16"),
                             ("Limites et références", "17 à 18")])
# 3
titre("1. Problème et objectif")
p("L’objectif est de distinguer les observations étiquetées IRC des observations sans IRC à partir de mesures cliniques et biologiques. Il s’agit d’une classification supervisée binaire : chaque ligne associe des variables explicatives à une classe connue.")
p("Dans un contexte de dépistage, un faux négatif correspond à une observation IRC classée sans IRC. Nous accordons donc une attention particulière à la sensibilité. Un faux positif reste coûteux : il peut provoquer une inquiétude ou un examen supplémentaire. Le choix du modèle examine les deux types d’erreur.")
sous("Périmètre")
p("Le prototype permet de charger un CSV, de choisir la cible et un algorithme, de visualiser les résultats du test et de saisir un profil. Le résultat affiché comprend la classe prédite et la probabilité estimée de la classe positive. L’application ne constitue pas un dispositif de diagnostic.")
sous("Question étudiée")
p("Quel modèle offre un compromis adapté entre sensibilité, spécificité et F1 sur les données disponibles ? La sélection repose sur la validation croisée de l’apprentissage ; le test est réservé à l’évaluation finale.")
p("Lorsqu’un profil est saisi, l’interface le transmet au modèle sauvegardé. Celui-ci applique les transformations utilisées pendant l’apprentissage, puis renvoie une classe et une probabilité estimée.")
# 4
titre("2. Source et répartition des classes")
p("Le jeu Chronic Kidney Disease a été déposé dans le répertoire UCI en 2015. La fiche attribue les données à L. Rubini, P. Soundarapandian et P. Eswaran. Elle décrit des observations hospitalières recueillies en Inde. La licence indiquée est CC BY 4.0.")
p("Le fichier contient 24 variables explicatives et une cible : ckd pour IRC et notckd pour absence d’IRC. Après contrôle, on compte 250 observations positives (62,5 %) et 150 négatives (37,5 %). Une règle prédisant toujours la classe majoritaire atteindrait donc 62,5 % sur une séparation stratifiée.")
image("classes.png", 12, "Figure 1. Répartition des classes dans les 400 observations.")
p("Le rapport entre les classes est de 5 pour 3. Cette différence reste modérée, mais elle justifie de présenter les résultats par classe : un modèle peut obtenir une exactitude supérieure à 60 % sans détecter les observations négatives.")
# 5
titre("3. Dictionnaire des variables (1/2)")
p("Les codes sont ceux du fichier source. Les variables sg, al et su sont conservées comme catégories dans le pipeline ; les autres mesures numériques sont imputées puis standardisées.")
dico1 = [
("age","Âge en années","Numérique"),("bp","Pression artérielle, mmHg","Numérique"),
("sg","Densité urinaire","Catégorie ordonnée"),("al","Albumine, niveau 0 à 5","Catégorie ordonnée"),
("su","Sucre urinaire, niveau 0 à 5","Catégorie ordonnée"),("rbc","Aspect des globules rouges","Catégorie"),
("pc","Aspect des cellules de pus","Catégorie"),("pcc","Amas de cellules de pus","Catégorie"),
("ba","Présence de bactéries","Catégorie"),("bgr","Glycémie aléatoire, mg/dL","Numérique"),
("bu","Urée sanguine, mg/dL","Numérique"),("sc","Créatinine sérique, mg/dL","Numérique")]
tableau(["Code","Signification","Type"], dico1)
p("Les catégories ordinales ont un ordre naturel, mais l’encodage retenu ne suppose pas un écart linéaire entre niveaux. Une autre représentation pourrait être étudiée dans une analyse ultérieure.")
p("Dans le fichier ARFF, les modalités de rbc et pc sont normal et abnormal ; pcc et ba utilisent present et notpresent. Nous remplaçons les « ? » par des valeurs manquantes avant le prétraitement.")
# 6
titre("3. Dictionnaire des variables (2/2)")
dico2 = [
("sod","Sodium, mEq/L","Numérique"),("pot","Potassium, mEq/L","Numérique"),
("hemo","Hémoglobine","Numérique"),("pcv","Volume globulaire","Numérique"),
("wbcc","Numération des globules blancs","Numérique"),("rbcc","Numération des globules rouges","Numérique"),
("htn","Hypertension","Catégorie"),("dm","Diabète","Catégorie"),
("cad","Maladie coronarienne","Catégorie"),("appet","Appétit","Catégorie"),
("pe","Œdème des pieds","Catégorie"),("ane","Anémie","Catégorie"),
("class","IRC ou sans IRC","Cible")]
tableau(["Code","Signification","Type"], dico2)
p("Les indicateurs cliniques utilisent des modalités oui/non, bon/faible ou présent/absent selon la variable. Les codes textuels restent dans les données pour conserver la traçabilité ; l’interface présente des libellés français.")
p("Les valeurs manquantes sont particulièrement nombreuses pour rbcc et wbcc : 131 et 106 observations sur 400. Les variables htn, dm et cad comptent chacune deux absences. La cible est complète et n’entre jamais dans les prédicteurs.")
# 7
titre("4. Qualité des données")
p("Le fichier ARFF fourni contient quelques anomalies de format. Les observations 70 et 73 comportent une virgule finale qui ajoute un champ vide. À l’observation 370, un champ vide supplémentaire décale la fin de la ligne. Le CSV officiel UCI confirme les valeurs attendues.")
p("Le script retire ces trois champs précis, harmonise les espaces et les écritures numériques, puis compare chaque valeur des 400 lignes à la référence UCI. Les 25 colonnes et les 400 cibles sont contrôlées. Aucune observation n’est supprimée ; aucun doublon exact n’a été trouvé après harmonisation.")
image("manquants.png", 13, "Figure 2. Valeurs manquantes par variable, avant imputation.")
p("Les absences sont importantes pour rbc (152), rbcc (131) et wbcc (106). La cible ne contient pas de valeur manquante. Un « ? » représente une absence ; les zéros des variables ordinales ne sont pas automatiquement des absences.")
p("Les corrections concernent le format des lignes 70, 73 et 370, numérotées à partir de la première observation. Pour la dernière, le retrait du champ vide supplémentaire rétablit la séquence des modalités. La comparaison avec le CSV UCI confirme ensuite les 25 valeurs de chaque ligne.")
# 8
titre("5. Exploration des mesures")
image("creatinine.png", 12, "Figure 3. Distribution de la créatinine sérique selon la classe.")
p("Les distributions de créatinine diffèrent entre les classes, mais des observations se chevauchent. Une variable seule ne suffit pas à établir une règle clinique. Les valeurs extrêmes sont conservées faute de preuve qu’elles résultent d’une erreur.")
image("correlations.png", 11, "Figure 4. Corrélations de Pearson entre mesures numériques disponibles.")
p("La corrélation mesure une association linéaire sur les valeurs disponibles. Elle peut varier selon les absences et ne démontre aucune causalité.")
# 9
titre("6. Prétraitement")
p("Nous corrigeons d’abord les erreurs de format à partir de la source. Les transformations qui dépendent des données sont ensuite ajustées sur les seules observations d’apprentissage de chaque pli.")
sous("Valeurs manquantes")
p("Pour les mesures numériques, la médiane de l’apprentissage remplace les valeurs absentes. Elle est moins sensible aux valeurs extrêmes que la moyenne. Pour les catégories, la modalité la plus fréquente est utilisée. Ces méthodes sont reproductibles. Elles peuvent toutefois réduire la variabilité et ne permettent pas d’expliquer pourquoi certaines valeurs manquent.")
sous("Encodage et échelle")
p("L’encodage one-hot crée une indicatrice par modalité. Les catégories inconnues sont ignorées par l’encodeur lors de la transformation. La standardisation soustrait la moyenne et divise par l’écart type de l’apprentissage. Elle est utile au SVM ; elle n’est pas nécessaire aux arbres, mais reste dans le pipeline commun.")
sous("Prévention des fuites")
p("Le pipeline regroupe imputation, encodage, standardisation et classifieur. Ainsi, une observation de validation ou de test ne participe pas au calcul des statistiques utilisées pour la transformer.")
p("La correction des champs excédentaires est une opération de format vérifiée à la source. Elle précède la séparation. En revanche, les médianes et les modalités fréquentes dépendent des observations : elles sont donc calculées à l’intérieur du pipeline.")
# 10
titre("7. Séparation et validation")
p("Nous réservons 20 % des données au test, soit 80 observations, en conservant les proportions des classes. Les 320 autres observations servent à l’apprentissage. La graine 42 rend cette séparation reproductible. La stratification conserve les proportions de classes : 200 positives et 120 négatives à l’apprentissage ; 50 positives et 30 négatives au test.")
p("Sur l’apprentissage, une validation croisée stratifiée à cinq plis est utilisée. Chaque configuration est entraînée sur quatre plis et évaluée sur le cinquième. Chaque pli sert une fois à la validation. Le F1 moyen et son écart type sont enregistrés pour la configuration choisie.")
sous("Sélection sans consulter le test")
p("Chaque famille est réglée par recherche sur grille avec le F1 comme critère de réajustement. Parmi les modèles dont le F1 moyen en validation se situe à moins de 0,02 du meilleur, nous retenons celui dont le rappel moyen est le plus élevé. En cas d’égalité, le F1 départage les modèles.")
p("Nous évaluons le modèle sur le test après la sélection. Les scores de validation du réglage peuvent être optimistes, car les mêmes plis servent à choisir les paramètres. Une validation imbriquée apporterait une estimation plus indépendante.")
p("Chaque pli de validation contient environ 64 observations. Les paramètres sont évalués sur les mêmes plis pour les trois familles. Le modèle sauvegardé est ajusté sur les 320 observations d’apprentissage après la recherche.")
# 11
titre("8. Modèles comparés")
sous("Arbre de décision")
p("L’arbre sépare les observations par des règles successives. Sa profondeur et le nombre minimal de cas par feuille contrôlent sa complexité. La grille explore les profondeurs 2, 4, 6 et sans limite, ainsi que deux tailles minimales de feuille. La configuration retenue est de profondeur 6, avec une feuille minimale de 1.")
sous("Forêt aléatoire")
p("La forêt agrège plusieurs arbres construits sur des échantillons et des sous-ensembles de variables. La grille compare 100 et 250 arbres, avec une profondeur maximale de 4 ou sans limite. La configuration retenue utilise 100 arbres de profondeur maximale 4.")
sous("Machine à vecteurs de support")
p("Le SVM cherche une frontière séparant les classes. La grille compare trois valeurs de C et deux réglages de gamma. Le meilleur réglage utilise C = 0,1 et gamma = scale. Un calibrage sigmoidique à trois plis fournit une estimation de probabilité à partir des scores du SVM ; il reste inclus dans le pipeline d’apprentissage.")
p("L’arbre fournit des règles faciles à lire mais peut varier avec l’échantillon. La forêt réduit cette variabilité en agrégeant des arbres. Le SVM utilise une frontière plus flexible après standardisation ; son calibrage ajoute un coût de calcul et ne garantit pas la fiabilité des probabilités hors du jeu étudié.")
# 12
titre("9. Indicateurs d’évaluation")
p("La classe positive est ckd. La matrice de confusion distingue les vrais positifs (VP), vrais négatifs (VN), faux positifs (FP) et faux négatifs (FN). Les lignes représentent la classe réelle et les colonnes la classe prédite.")
tableau(["","Prédit sans IRC","Prédit IRC"], [("Réel sans IRC","VN","FP"),("Réel IRC","FN","VP")])
p("L’exactitude est la proportion de prédictions correctes. La précision vaut VP / (VP + FP) ; elle mesure la part des positifs prédits qui sont réellement positifs. La sensibilité vaut VP / (VP + FN) ; elle mesure la part des cas IRC détectés.")
p("La spécificité vaut VN / (VN + FP). Le F1 est la moyenne harmonique de la précision et de la sensibilité. La courbe ROC compare la sensibilité au taux de faux positifs pour différents seuils ; l’AUC résume la capacité de classement sur ces seuils.")
p("Ces indicateurs décrivent le jeu évalué. Leur valeur dépend de la composition de l’échantillon et du seuil de décision ; elle ne fournit pas une garantie individuelle.")
p("Le modèle de référence prédit toujours IRC. Sur le test, son exactitude est de 62,5 %, sa sensibilité de 100 % et sa spécificité de 0 %. Son F1 est de 76,9 % et son AUC de 0,5. Cet exemple montre pourquoi la sensibilité doit être interprétée avec la spécificité.")
# 13
titre("10. Résultats sur le test")
lignes = []
for nom, info in D["modeles"].items():
    t = info["test"]
    lignes.append([nom,pct(info["cv_f1"]),pct(t["exactitude"]),pct(t["rappel"]),pct(t["specificite"])])
tableau(["Modèle","F1 CV","Exactitude","Sensibilité","Spécificité"], lignes)
p("Les valeurs de F1 CV proviennent des cinq plis d’apprentissage. Les autres colonnes décrivent le test de 80 observations. Le modèle retenu est le SVM, dont le F1 et le rappel moyens en validation sont les plus élevés parmi les configurations sélectionnées.")
tableau(["Modèle", "Précision", "F1 test", "AUC"],
        [(nom,pct(info["test"]["precision"]),pct(info["test"]["f1"]),f"{info['test']['auc']:.3f}".replace(".",","))
         for nom,info in D["modeles"].items()])
image("confusion.png", 11, "Figure 5. Matrice de confusion du SVM retenu.")
p("Le SVM classe correctement 30 observations sans IRC et 49 observations IRC. Il manque un cas IRC et ne produit aucun faux positif sur ce test. La précision est de 100 % et le F1 de 99,0 % ; une seule erreur suffit à modifier sensiblement ces mesures.")
# 14
titre("11. Courbes ROC et choix du modèle")
image("roc.png", 12, "Figure 6. Courbes ROC des trois modèles sur le test.")
p("Les AUC mesurées sont de 0,967 pour l’arbre, 0,998 pour la forêt et 0,997 pour le SVM. L’AUC décrit le classement des scores sur plusieurs seuils ; elle peut donc différer de l’exactitude au seuil utilisé pour prédire.")
p("Le SVM a été choisi avant l’examen du test, à partir de la validation croisée. Sur le test, il atteint 98 % de sensibilité et 100 % de spécificité. L’arbre atteint 100 % de sensibilité avec deux faux positifs ; la forêt présente un faux négatif et deux faux positifs. Le faible nombre d’erreurs empêche de conclure à une supériorité clinique.")
tableau(["Modèle", "VN", "FP", "FN", "VP"],
        [(nom,info["test"]["matrice"][0][0],info["test"]["matrice"][0][1],
          info["test"]["matrice"][1][0],info["test"]["matrice"][1][1])
         for nom,info in D["modeles"].items()])
p("Pour le SVM, le seul désaccord concerne une observation positive classée sans IRC. Modifier le seuil pourrait changer le compromis entre faux négatifs et faux positifs ; ce seuil devrait être étudié sur des données de validation indépendantes.")
# 15
titre("12. Application Streamlit")
p("L’application suit trois étapes : charger les données, préparer le modèle, puis saisir un profil. Le CSV est affiché avec ses dimensions, ses premières lignes et les absences par colonne. L’utilisateur peut choisir la cible, la classe positive et l’algorithme, ou charger le modèle sauvegardé pour le jeu fourni.")
image("application_chargement.png", 14, "Figure 7. Chargement du jeu CKD dans l’interface.")
p("Après entraînement ou chargement, l’interface affiche la matrice de confusion, le rapport de classification et la courbe ROC. Les champs sont créés à partir des variables : saisie numérique ou liste de modalités. Les messages d’erreur expliquent les problèmes de fichier ou de cible.")
p("Le modèle sauvegardé contient le prétraitement et le classifieur. L’application utilise le même découpage reproductible pour afficher les mesures du test. Un CSV importé doit comporter une cible à deux classes ; l’utilisateur indique la classe positive.")
# 16
titre("13. Démonstration des prédictions")
p("Le formulaire affiche un voyant et la probabilité estimée de la classe positive. Les exemples de démonstration sont construits à partir du jeu fourni, avec complétion des valeurs manquantes. Ils illustrent l’interface et ne représentent pas une validation clinique.")
image("application_positive.png", 13, "Figure 8. Exemple de prédiction positive.")
image("application_negative.png", 13, "Figure 9. Exemple de prédiction négative.")
# 17
titre("14. Limites et précautions")
p("Le jeu ne comporte que 400 observations issues d’un contexte hospitalier particulier. Une séparation aléatoire interne ne mesure pas la performance dans une autre population, à une autre période ou dans un autre établissement. Une validation externe serait nécessaire avant toute utilisation réelle.")
p("Les données manquantes peuvent dépendre de l’état des patients ou des pratiques de mesure. L’imputation choisie ne corrige pas nécessairement ces biais. Les variables biologiques peuvent être liées aux critères ayant servi à établir les étiquettes, ce qui peut contribuer aux scores élevés.")
p("Le test ne contient que 50 observations positives et 30 négatives. Les estimations sont donc sensibles à quelques erreurs. La fiabilité des probabilités calibrées doit être étudiée sur des données indépendantes, dans la population visée.")
p("Le prototype affiche une mention d’usage pédagogique. Il ne remplace pas un avis médical et ne doit pas guider une décision de soins.")
p("Une prochaine étude pourrait comparer plusieurs séparations ou utiliser une validation imbriquée, puis mesurer la calibration sur une cohorte externe. Il faudrait aussi examiner les performances par sous-groupe si des données adaptées étaient disponibles.")
# 18
titre("15. Conclusion et références")
p("Nous avons comparé trois modèles après avoir vérifié et préparé les données, puis intégré le modèle retenu à une interface de démonstration. Le SVM calibré a été retenu selon la règle de sélection définie sur l’apprentissage. Le test interne montre un faux négatif et aucun faux positif, sans établir la généralisation clinique.")
sous("Reproduction")
p("Installer Python 3.11 et les dépendances indiquées dans requirements-local.txt. Exécuter python scripts/entrainer.py puis streamlit run app.py. Le script enregistre les métriques, les figures et le pipeline dans les dossiers results/ et models/. Le README décrit les étapes complètes.")
sous("Références")
p("Rubini, L., Soundarapandian, P. et Eswaran, P. (2015). Chronic Kidney Disease [jeu de données]. UCI Machine Learning Repository. https://doi.org/10.24432/C5G020. Licence CC BY 4.0.")
p("Scikit-learn. Documentation : pipelines, validation croisée, métriques et calibration des probabilités. https://scikit-learn.org/stable/")
p("Streamlit. Documentation de l’interface. https://docs.streamlit.io/")
doc.save(R / "report/Rapport_IRC.docx")
