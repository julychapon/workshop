"""Fichier de résultats JSON et sélection du meilleur entraînement."""

import json
from pathlib import Path
from typing import Protocol

from monitoring_ml.training import RunResult


class ResultStore(Protocol):
    def append(self, runs: list[RunResult]) -> None: ...
    def load(self) -> list[RunResult]: ...


class JsonResultStore:
    """Historique de tous les entraînements, ajoutés session après session."""

    def __init__(self, path: Path):
        self._path = Path(path)

    def load(self) -> list[RunResult]:
        if not self._path.exists():
            return []
        with self._path.open(encoding="utf-8") as f:
            data = json.load(f)
        return [RunResult.from_dict(item) for item in data]

    def append(self, runs: list[RunResult]) -> None:
        all_runs = self.load() + list(runs)
        self._path.parent.mkdir(parents=True, exist_ok=True)
        with self._path.open("w", encoding="utf-8") as f:
            json.dump([r.to_dict() for r in all_runs], f, indent=2, ensure_ascii=False)


class BestRunSelector:
    """Parse les résultats et choisit l'entraînement qui maximise la métrique suivie."""

    def __init__(self, metric: str):
        self._metric = metric

    def select(self, runs: list[RunResult]) -> RunResult:
        if not runs:
            raise ValueError("aucun entraînement à comparer")
        missing = [r.run_id for r in runs if self._metric not in r.metrics]
        if missing:
            raise KeyError(f"métrique '{self._metric}' absente pour {missing}")
        # À métrique égale, on départage par le F1 pour ne pas favoriser un modèle
        # qui prédirait « malin » partout.
        return max(runs, key=lambda r: (r.metrics[self._metric], r.metrics.get("f1", 0.0)))
