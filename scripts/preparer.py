"""Prépare le CSV depuis les fichiers originaux vérifiés."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.donnees import preparer_fichier

if __name__ == "__main__":
    donnees = preparer_fichier()
    print(f"CSV préparé : {len(donnees)} observations, {len(donnees.columns)} colonnes.")
