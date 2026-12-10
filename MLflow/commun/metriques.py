"""Métriques de classification, identiques pour les deux versions afin de pouvoir les comparer."""

from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score


def evaluer(y_vrai, y_predit) -> dict:
    return {
        "accuracy": float(accuracy_score(y_vrai, y_predit)),
        "precision": float(precision_score(y_vrai, y_predit, zero_division=0)),
        "recall": float(recall_score(y_vrai, y_predit, zero_division=0)),
        "f1": float(f1_score(y_vrai, y_predit, zero_division=0)),
    }
