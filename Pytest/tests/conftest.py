"""Fixtures partagées par tous les tests."""

from datetime import datetime, timedelta, timezone

import numpy as np
import pytest
from sklearn.datasets import make_classification

from monitoring_ml.data import Dataset
from monitoring_ml.training import RunResult

N_FEATURES = 5


@pytest.fixture
def petit_dataset() -> Dataset:
    """Jeu synthétique, petit et bien séparable : les tests restent rapides et déterministes."""
    x, y = make_classification(
        n_samples=200, n_features=N_FEATURES, n_informative=3, n_redundant=0,
        class_sep=2.0, random_state=0,
    )
    return Dataset(features=x, labels=y)


@pytest.fixture
def fake_clock():
    """Horloge contrôlée : chaque appel avance d'une seconde."""
    state = {"now": datetime(2026, 1, 1, tzinfo=timezone.utc)}

    def clock():
        state["now"] += timedelta(seconds=1)
        return state["now"]

    return clock


def make_run(run_id: str, session_id: str, recall: float, f1: float = 0.9, minute: int = 0) -> RunResult:
    return RunResult(
        run_id=run_id,
        session_id=session_id,
        params={"max_depth": 2},
        metrics={"accuracy": 0.9, "precision": 0.9, "recall": recall, "f1": f1},
        trained_at=f"2026-01-01T00:{minute:02d}:00+00:00",
    )


@pytest.fixture
def historique_sain() -> list[RunResult]:
    return [
        make_run("s1-00", "s1", recall=0.93, minute=0),
        make_run("s1-01", "s1", recall=0.95, minute=1),
        make_run("s2-00", "s2", recall=0.96, minute=10),
    ]


@pytest.fixture
def historique_degrade() -> list[RunResult]:
    return [
        make_run("s1-00", "s1", recall=0.96, minute=0),
        make_run("s2-00", "s2", recall=0.70, minute=10),
        make_run("s2-01", "s2", recall=0.72, minute=11),
    ]


@pytest.fixture
def une_ligne() -> list[float]:
    return np.zeros(N_FEATURES).tolist()
