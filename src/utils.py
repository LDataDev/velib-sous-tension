"""Fonctions utilitaires partagées : métriques, chrono, log de résultats."""
import json
import os
import time
from sklearn.metrics import recall_score, precision_score, f1_score, average_precision_score

RESULTATS_FILE = "resultats.json"


def scores(y_true, y_pred, y_score=None):
    """Renvoie un dict de métriques adaptées au déséquilibre. 
    y_score est le score continu (probabilité) pour l'AUPRC, optionnel."""
    out = {
        "rappel":    recall_score(y_true, y_pred),
        "précision": precision_score(y_true, y_pred, zero_division=0),
        "F1":        f1_score(y_true, y_pred),
    }
    if y_score is not None:
        out["AUPRC"] = average_precision_score(y_true, y_score)
    return {k: round(v, 3) for k, v in out.items()}


class Chrono:
    """Chronomètre : with Chrono('étape'): ... affiche le temps à la sortie."""
    def __init__(self, label=""):
        self.label = label

    def __enter__(self):
        self._t = time.perf_counter()
        return self

    def __exit__(self, *args):
        self.duree = round(time.perf_counter() - self._t, 1)
        print(f"-> {self.duree} s")


def log_resultat(cle, valeur):
    """Ajoute une entrée dans resultats.json (clé -> dict de scores)."""
    data = {}
    if os.path.exists(RESULTATS_FILE):
        with open(RESULTATS_FILE) as f:
            data = json.load(f)
    data[cle] = valeur
    with open(RESULTATS_FILE, "w") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)


def reset_resultats():
    """Réinitialise le fichier de résultats (appelé au début du pipeline)."""
    with open(RESULTATS_FILE, "w") as f:
        json.dump({}, f, indent=2)