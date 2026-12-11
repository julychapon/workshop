"""Où MLflow range les runs et les artefacts (modèles, fichiers).

- Par défaut, en local : base SQLite `MLflow/mlflow.db` et artefacts dans
  `MLflow/mlartifacts/`, quel que soit le dossier d'où l'on lance les scripts.
- Si la variable MLFLOW_TRACKING_URI vaut l'adresse d'un serveur MLflow
  (http:// ou https://, par exemple un serveur partagé par ngrok), les runs y
  sont envoyés. Les artefacts sont alors confiés au serveur.
"""

import os
from pathlib import Path

import mlflow

RACINE = Path(__file__).resolve().parent.parent


def est_distant(tracking_uri: str) -> bool:
    return tracking_uri.startswith(("http://", "https://"))


class Suivi:
    def __init__(self, tracking_uri: str, dossier_artefacts: Path):
        self.tracking_uri = tracking_uri
        self._dossier_artefacts = Path(dossier_artefacts)

    @classmethod
    def par_defaut(cls) -> "Suivi":
        uri = os.environ.get("MLFLOW_TRACKING_URI") or f"sqlite:///{RACINE / 'mlflow.db'}"
        return cls(uri, RACINE / "mlartifacts")

    def experience(self, nom: str) -> str:
        """Active l'expérience `nom`, en la créant si besoin, et renvoie son identifiant."""
        mlflow.set_tracking_uri(self.tracking_uri)
        existante = mlflow.get_experiment_by_name(nom)
        if existante is None:
            # Sur un serveur distant, on laisse le serveur choisir où ranger les
            # fichiers : un dossier de notre machine n'aurait pas de sens pour lui.
            emplacement = None if est_distant(self.tracking_uri) else (self._dossier_artefacts / nom).as_uri()
            mlflow.create_experiment(nom, artifact_location=emplacement)
        mlflow.set_experiment(nom)
        return mlflow.get_experiment_by_name(nom).experiment_id
