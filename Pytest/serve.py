"""Lance l'API et le dashboard : http://127.0.0.1:5000/dashboard"""

import logging

from monitoring_ml.alerts import AlertEngine, RegressionRule, ThresholdRule
from monitoring_ml.api import create_app
from monitoring_ml.config import Settings
from monitoring_ml.health import RequestMonitor
from monitoring_ml.registry import ModelStore
from monitoring_ml.results import JsonResultStore


def build_app(settings: Settings = Settings()):
    model, best_run = ModelStore(settings.models_dir).load()
    alert_engine = AlertEngine([
        ThresholdRule(settings.monitored_metric, settings.metric_threshold),
        RegressionRule(settings.monitored_metric, settings.max_drop),
    ])
    return create_app(
        model=model,
        best_run=best_run,
        result_store=JsonResultStore(settings.results_path),
        alert_engine=alert_engine,
        monitor=RequestMonitor(),
        monitored_metric=settings.monitored_metric,
        metric_threshold=settings.metric_threshold,
        expected_features=settings.expected_features,
    )


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
    build_app().run(host="127.0.0.1", port=5000)
