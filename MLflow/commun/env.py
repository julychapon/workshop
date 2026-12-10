"""Lecture du fichier MLflow/.env (secrets jamais écrits dans le code)."""

import os
from pathlib import Path

RACINE = Path(__file__).resolve().parent.parent


def charger_env(chemin: Path = RACINE / ".env") -> None:
    """Charge les variables du fichier .env dans os.environ, sans écraser celles déjà définies."""
    if not chemin.exists():
        return
    for ligne in chemin.read_text(encoding="utf-8").splitlines():
        ligne = ligne.strip()
        if ligne and not ligne.startswith("#") and "=" in ligne:
            cle, valeur = ligne.split("=", 1)
            os.environ.setdefault(cle.strip(), valeur.strip().strip('"').strip("'"))
