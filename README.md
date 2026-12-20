# Prédiction pédagogique de l’insuffisance rénale chronique

Projet de licence : exploration d’un jeu de données UCI, comparaison de trois classifieurs et application Streamlit en français. L’outil est pédagogique et ne remplace pas un avis médical.

## Installation

Python 3.11 est recommandé. Depuis la racine du projet :

~~~bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-local.txt
~~~

Sous Windows, activer l’environnement avec .venv\Scripts\activate.

## Reproduire les résultats

~~~bash
python scripts/preparer.py
python scripts/entrainer.py
streamlit run app.py
~~~

Le script d’entraînement prépare également les données. Il compare un arbre, une forêt et un SVM calibré, règle les paramètres par validation croisée stratifiée sur l’apprentissage et conserve 20 % des observations pour le test. La graine est 42. Le choix utilise le rappel en validation parmi les modèles dont le F1 en validation est à moins de 0,02 du meilleur. Le test est évalué après ce choix.

Les résultats sont enregistrés dans results/, les figures dans results/figures/ et le pipeline sélectionné dans models/modele_irc.joblib. Le modèle sauvegardé a été ajusté sur les 320 observations d’apprentissage. Les versions des bibliothèques principales sont fixées dans requirements.txt.

## Utiliser l’application

1. Sélectionner le jeu fourni ou importer un CSV à deux classes.
2. Choisir la cible et la classe positive, puis entraîner un algorithme. Pour le jeu fourni et la classe ckd, il est aussi possible de charger le modèle retenu.
3. Consulter les mesures sur le jeu de test.
4. Renseigner le formulaire et cliquer sur **Prédire**. Les exemples proposés servent uniquement à la démonstration.

L’application ne charge que le modèle local livré avec le projet. Ne pas remplacer ce fichier par un modèle provenant d’une source inconnue.

## Données et correction

Source : Rubini, Soundarapandian et Eswaran (2015), *Chronic Kidney Disease*, UCI Machine Learning Repository, [DOI 10.24432/C5G020](https://doi.org/10.24432/C5G020). Licence [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Le CSV de référence est fourni par [UCI](https://archive.ics.uci.edu/static/public/336/data.csv).

Les archives originales sont conservées dans data/original/. Les observations 70 et 73 de l’ARFF ont un champ vide après la classe ; l’observation 370 contient un champ vide supplémentaire dans les variables nominales. Le script retire ces champs précis et compare chaque valeur au CSV UCI après harmonisation de l’écriture. Il s’arrête en cas d’écart. Les valeurs « ? » restent manquantes dans le CSV préparé ; l’imputation est apprise dans le pipeline.

## Organisation

- src/donnees.py : lecture, contrôle et correction documentée.
- src/modeles.py : prétraitement, modèles et métriques.
- scripts/entrainer.py : exploration, réglage et évaluation.
- app.py : interface Streamlit.
- report/, presentation/, demo/ : supports de restitution.

## Démonstration

La vidéo et les captures proviennent de l’interface locale. Pour les régénérer sur macOS avec Chrome installé :

~~~bash
python -m pip install playwright imageio-ffmpeg
streamlit run app.py --server.address 127.0.0.1 --server.port 8501
~~~

Dans un second terminal, lancer python scripts/capturer_demo.py. Adapter le chemin de Chrome dans ce script si nécessaire.

## Limites

Le jeu contient 400 observations et provient d’un contexte hospitalier particulier. Les performances du test ne démontrent pas la validité clinique ni la généralisation à une autre population. Les probabilités sont des estimations du modèle.

## Supports de restitution

Le rapport modifiable et son PDF sont dans report/, le diaporama dans presentation/ et la vidéo dans demo/. Pour régénérer le document Word :

~~~bash
python -m pip install -r requirements_livrables.txt
python scripts/produire_rapport.py
~~~

Le PDF peut être exporté depuis Word ou LibreOffice. Avant la remise, compléter les noms, le groupe et le lien du dépôt sur la page de garde.

## Déploiement Vercel

Le point d’entrée api/index.py fournit une interface HTTP utilisant les mêmes modèles et traitements que l’application Streamlit locale. Vercel installe requirements.txt. Les dépendances locales sont dans requirements-local.txt.
