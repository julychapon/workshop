"""Où MLflow range les runs (base SQLite) et les artefacts (modèles, fichiers).

Tout est rangé dans le dossier MLflow/, quel que soit le dossier d'où l'on lance
les scripts, pour que `mlflow ui` retrouve tout.
"""

from pathlib import Path

import mlflow

RACINE = Path(__file__).resolve().parent.parent


class Suivi:
    def __init__(self, tracking_uri: str, dossier_artefacts: Path):
        self._tracking_uri = tracking_uri
        self._dossier_artefacts = Path(dossier_artefacts)

    @classmethod
    def par_defaut(cls) -> "Suivi":
        return cls(f"sqlite:///{RACINE / 'mlflow.db'}", RACINE / "mlartifacts")

    def experience(self, nom: str) -> None:
        """Active l'expérience `nom`, en la créant si besoin."""
        mlflow.set_tracking_uri(self._tracking_uri)
        if mlflow.get_experiment_by_name(nom) is None:
            mlflow.create_experiment(nom, artifact_location=(self._dossier_artefacts / nom).as_uri())
        mlflow.set_experiment(nom)
