"""Santé de l'API : compteurs de requêtes, erreurs et latence.

Conformément au RGPD, on ne journalise jamais les données envoyées
(mesures médicales) : seulement des compteurs et des durées.
"""

from threading import Lock


class RequestMonitor:
    def __init__(self):
        self._lock = Lock()
        self._requests = 0
        self._errors = 0
        self._total_latency_ms = 0.0

    def record(self, latency_ms: float, error: bool) -> None:
        with self._lock:
            self._requests += 1
            self._errors += int(error)
            self._total_latency_ms += latency_ms

    def snapshot(self) -> dict:
        with self._lock:
            mean = self._total_latency_ms / self._requests if self._requests else 0.0
            return {
                "requests": self._requests,
                "errors": self._errors,
                "error_rate": self._errors / self._requests if self._requests else 0.0,
                "mean_latency_ms": round(mean, 3),
            }
