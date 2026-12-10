"""Sauvegarde et chargement du modèle servi par l'API."""

import json
from pathlib import Path

import joblib

from monitoring_ml.training import Classifier, RunResult


class ModelStore:
    def __init__(self, directory: Path):
        self._directory = Path(directory)

    @property
    def _model_path(self) -> Path:
        return self._directory / "best_model.joblib"

    @property
    def _run_path(self) -> Path:
        return self._directory / "best_run.json"

    def save(self, model: Classifier, run: RunResult) -> None:
        self._directory.mkdir(parents=True, exist_ok=True)
        joblib.dump(model, self._model_path)
        self._run_path.write_text(json.dumps(run.to_dict(), indent=2), encoding="utf-8")

    def load(self) -> tuple[Classifier, RunResult]:
        if not self._model_path.exists():
            raise FileNotFoundError(
                f"aucun modèle dans {self._directory} : lancer d'abord train.py"
            )
        model = joblib.load(self._model_path)
        run = RunResult.from_dict(json.loads(self._run_path.read_text(encoding="utf-8")))
        return model, run
