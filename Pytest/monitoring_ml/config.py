"""Réglages du projet, réunis à un seul endroit."""

from dataclasses import dataclass, field
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent


@dataclass(frozen=True)
class Settings:
    # Métrique suivie : le rappel (recall). Sur un diagnostic de cancer, rater
    # une tumeur maligne (faux négatif) coûte bien plus cher qu'une fausse alerte.
    monitored_metric: str = "recall"
    # En dessous de ce seuil, le dashboard lève une alerte critique.
    metric_threshold: float = 0.90
    # Baisse tolérée entre deux sessions d'entraînement avant alerte.
    max_drop: float = 0.05
    expected_features: int = 30
    test_size: float = 0.25
    seed: int = 42
    param_grid: dict = field(
        default_factory=lambda: {
            "n_estimators": [10, 50, 100],
            "max_depth": [2, 4, None],
        }
    )
    results_path: Path = PROJECT_ROOT / "results" / "runs.json"
    models_dir: Path = PROJECT_ROOT / "models"
