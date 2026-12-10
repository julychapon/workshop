"""API Flask : prédiction avec le meilleur modèle + dashboard de monitoring."""

import logging
import time

import numpy as np
from flask import Flask, jsonify, render_template, request

from monitoring_ml.alerts import AlertEngine
from monitoring_ml.health import RequestMonitor
from monitoring_ml.results import ResultStore
from monitoring_ml.training import Classifier, RunResult

logger = logging.getLogger("monitoring_ml.api")


class InvalidPayload(ValueError):
    pass


def parse_features(payload, expected_features: int) -> np.ndarray:
    if not isinstance(payload, dict) or "features" not in payload:
        raise InvalidPayload("le corps doit être un JSON {\"features\": [[...], ...]}")
    try:
        x = np.asarray(payload["features"], dtype=float)
    except (TypeError, ValueError):
        raise InvalidPayload("les features doivent être des nombres")
    if x.ndim == 1:
        x = x.reshape(1, -1)
    if x.ndim != 2 or x.shape[1] != expected_features:
        raise InvalidPayload(f"chaque ligne doit contenir {expected_features} valeurs")
    if not np.isfinite(x).all():
        raise InvalidPayload("valeurs manquantes ou infinies")
    return x


def create_app(
    model: Classifier,
    best_run: RunResult,
    result_store: ResultStore,
    alert_engine: AlertEngine,
    monitor: RequestMonitor,
    monitored_metric: str,
    metric_threshold: float,
    expected_features: int,
) -> Flask:
    app = Flask(__name__)

    @app.get("/health")
    def health():
        return jsonify(status="ok", model_run=best_run.run_id, **monitor.snapshot())

    @app.post("/predict")
    def predict():
        start = time.perf_counter()
        try:
            x = parse_features(request.get_json(silent=True), expected_features)
        except InvalidPayload as exc:
            monitor.record((time.perf_counter() - start) * 1000, error=True)
            logger.warning("requête rejetée : %s", exc)
            return jsonify(error=str(exc)), 400
        predictions = [int(p) for p in model.predict(x)]
        latency = (time.perf_counter() - start) * 1000
        monitor.record(latency, error=False)
        # Ni les mesures ni les prédictions ne sont journalisées (données de santé).
        logger.info("prédiction : %d ligne(s) en %.1f ms", len(predictions), latency)
        return jsonify(predictions=predictions, model_run=best_run.run_id)

    @app.get("/api/runs")
    def runs():
        history = result_store.load()
        return jsonify(
            metric=monitored_metric,
            threshold=metric_threshold,
            served_run=best_run.to_dict(),
            runs=[r.to_dict() for r in history],
            alerts=[a.to_dict() for a in alert_engine.evaluate(history)],
            health=monitor.snapshot(),
        )

    @app.get("/")
    @app.get("/dashboard")
    def dashboard():
        return render_template("dashboard.html", metric=monitored_metric)

    return app
