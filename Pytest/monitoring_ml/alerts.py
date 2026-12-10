"""Règles d'alerte sur l'historique des entraînements (détection d'incident)."""

from dataclasses import asdict, dataclass
from typing import Protocol

from monitoring_ml.training import RunResult


@dataclass(frozen=True)
class Alert:
    level: str  # "critical" ou "warning"
    rule: str
    message: str

    def to_dict(self) -> dict:
        return asdict(self)


class AlertRule(Protocol):
    def check(self, runs: list[RunResult]) -> list[Alert]: ...


def _sessions(runs: list[RunResult]) -> list[list[RunResult]]:
    """Regroupe les runs par session d'entraînement, dans l'ordre chronologique."""
    grouped: dict[str, list[RunResult]] = {}
    for run in sorted(runs, key=lambda r: r.trained_at):
        grouped.setdefault(run.session_id, []).append(run)
    return list(grouped.values())


class ThresholdRule:
    """Le meilleur modèle de la dernière session doit dépasser un seuil minimal."""

    def __init__(self, metric: str, minimum: float):
        self._metric = metric
        self._minimum = minimum

    def check(self, runs: list[RunResult]) -> list[Alert]:
        sessions = _sessions(runs)
        if not sessions:
            return []
        last = sessions[-1]
        best = max(r.metrics[self._metric] for r in last)
        if best < self._minimum:
            return [
                Alert(
                    level="critical",
                    rule="seuil",
                    message=(
                        f"session {last[0].session_id} : meilleur {self._metric} = {best:.3f}, "
                        f"sous le seuil de {self._minimum:.2f}. Vérifier les données puis réentraîner."
                    ),
                )
            ]
        return []


class RegressionRule:
    """Alerte si le meilleur score chute trop d'une session à la suivante."""

    def __init__(self, metric: str, max_drop: float):
        self._metric = metric
        self._max_drop = max_drop

    def check(self, runs: list[RunResult]) -> list[Alert]:
        sessions = _sessions(runs)
        if len(sessions) < 2:
            return []
        previous = max(r.metrics[self._metric] for r in sessions[-2])
        current = max(r.metrics[self._metric] for r in sessions[-1])
        drop = previous - current
        if drop > self._max_drop:
            return [
                Alert(
                    level="warning",
                    rule="régression",
                    message=(
                        f"{self._metric} passe de {previous:.3f} à {current:.3f} "
                        f"(baisse de {drop:.3f} > {self._max_drop:.2f})."
                    ),
                )
            ]
        return []


class AlertEngine:
    def __init__(self, rules: list[AlertRule]):
        self._rules = rules

    def evaluate(self, runs: list[RunResult]) -> list[Alert]:
        return [alert for rule in self._rules for alert in rule.check(runs)]
