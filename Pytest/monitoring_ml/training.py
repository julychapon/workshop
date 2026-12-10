"""Entraînement d'un modèle pour chaque jeu d'hyperparamètres et évaluation."""

from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Callable, Protocol

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score

from monitoring_ml.data import Dataset


class Classifier(Protocol):
    def fit(self, x, y): ...
    def predict(self, x): ...


class ModelFactory(Protocol):
    def __call__(self, **params) -> Classifier: ...


class RandomForestFactory:
    def __init__(self, seed: int):
        self._seed = seed

    def __call__(self, **params) -> Classifier:
        return RandomForestClassifier(random_state=self._seed, **params)


@dataclass(frozen=True)
class RunResult:
    run_id: str
    session_id: str
    params: dict
    metrics: dict
    trained_at: str
    extra: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {
            "run_id": self.run_id,
            "session_id": self.session_id,
            "params": self.params,
            "metrics": self.metrics,
            "trained_at": self.trained_at,
            "extra": self.extra,
        }

    @classmethod
    def from_dict(cls, data: dict) -> "RunResult":
        return cls(
            run_id=data["run_id"],
            session_id=data["session_id"],
            params=data["params"],
            metrics=data["metrics"],
            trained_at=data["trained_at"],
            extra=data.get("extra", {}),
        )


class Evaluator:
    """Calcule les métriques de classification binaire."""

    def evaluate(self, y_true: np.ndarray, y_pred: np.ndarray) -> dict:
        return {
            "accuracy": float(accuracy_score(y_true, y_pred)),
            "precision": float(precision_score(y_true, y_pred, zero_division=0)),
            "recall": float(recall_score(y_true, y_pred, zero_division=0)),
            "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        }


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


class HyperparameterSearch:
    """Entraîne un modèle par jeu d'hyperparamètres et mesure ses performances sur le test."""

    def __init__(
        self,
        model_factory: ModelFactory,
        evaluator: Evaluator,
        clock: Callable[[], datetime] = _utc_now,
    ):
        self._model_factory = model_factory
        self._evaluator = evaluator
        self._clock = clock

    def run(
        self, train: Dataset, test: Dataset, grid: list[dict], extra: dict | None = None
    ) -> list[tuple[RunResult, Classifier]]:
        session_id = self._clock().strftime("%Y%m%dT%H%M%S")
        outcomes = []
        for index, params in enumerate(grid):
            model = self._model_factory(**params)
            model.fit(train.features, train.labels)
            metrics = self._evaluator.evaluate(test.labels, model.predict(test.features))
            result = RunResult(
                run_id=f"{session_id}-{index:02d}",
                session_id=session_id,
                params=dict(params),
                metrics=metrics,
                trained_at=self._clock().isoformat(),
                extra=dict(extra or {}),
            )
            outcomes.append((result, model))
        return outcomes
