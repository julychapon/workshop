"""Tests d'intégration de l'API Flask (client de test, modèle simulé par un mock)."""

import logging
from unittest.mock import MagicMock

import numpy as np
import pytest

from monitoring_ml.alerts import AlertEngine, RegressionRule, ThresholdRule
from monitoring_ml.api import create_app
from monitoring_ml.health import RequestMonitor
from monitoring_ml.results import JsonResultStore
from tests.conftest import N_FEATURES, make_run


@pytest.fixture
def faux_modele():
    model = MagicMock()
    model.predict.side_effect = lambda x: np.ones(len(x), dtype=int)
    return model


@pytest.fixture
def store(tmp_path, historique_degrade):
    store = JsonResultStore(tmp_path / "runs.json")
    store.append(historique_degrade)
    return store


@pytest.fixture
def client(faux_modele, store):
    app = create_app(
        model=faux_modele,
        best_run=make_run("s2-01", "s2", recall=0.72),
        result_store=store,
        alert_engine=AlertEngine([ThresholdRule("recall", 0.90), RegressionRule("recall", 0.05)]),
        monitor=RequestMonitor(),
        monitored_metric="recall",
        metric_threshold=0.90,
        expected_features=N_FEATURES,
    )
    app.testing = True
    return app.test_client()


def test_health(client):
    body = client.get("/health").get_json()
    assert body["status"] == "ok"
    assert body["model_run"] == "s2-01"


def test_prediction_plusieurs_lignes(client, une_ligne, faux_modele):
    response = client.post("/predict", json={"features": [une_ligne, une_ligne]})
    assert response.status_code == 200
    assert response.get_json()["predictions"] == [1, 1]
    faux_modele.predict.assert_called_once()


def test_prediction_une_seule_ligne_a_plat(client, une_ligne):
    response = client.post("/predict", json={"features": une_ligne})
    assert response.get_json()["predictions"] == [1]


@pytest.mark.parametrize(
    "payload",
    [
        None,
        {"autre": 1},
        {"features": [[1.0, 2.0]]},
        {"features": [["a"] * N_FEATURES]},
        {"features": [[float("nan")] * N_FEATURES]},
    ],
    ids=["vide", "sans-cle", "mauvaise-taille", "texte", "nan"],
)
def test_requete_invalide_rejetee(client, payload, faux_modele):
    response = client.post("/predict", json=payload)
    assert response.status_code == 400
    assert "error" in response.get_json()
    faux_modele.predict.assert_not_called()


def test_les_erreurs_sont_comptees(client, une_ligne):
    client.post("/predict", json={"features": une_ligne})
    client.post("/predict", json={"autre": 1})
    health = client.get("/health").get_json()
    assert health["requests"] == 2
    assert health["errors"] == 1


def test_les_donnees_ne_sont_pas_journalisees(client, caplog):
    """RGPD : les mesures du patient n'apparaissent jamais dans les logs."""
    ligne = [123.456] * N_FEATURES
    with caplog.at_level(logging.INFO, logger="monitoring_ml.api"):
        client.post("/predict", json={"features": ligne})
    assert caplog.records, "la requête doit tout de même être tracée"
    assert "123.456" not in caplog.text


def test_api_runs_expose_historique_et_alertes(client):
    body = client.get("/api/runs").get_json()
    assert body["metric"] == "recall"
    assert len(body["runs"]) == 3
    niveaux = {a["level"] for a in body["alerts"]}
    assert niveaux == {"critical", "warning"}


def test_dashboard_s_affiche(client):
    response = client.get("/dashboard")
    assert response.status_code == 200
    html = response.get_data(as_text=True)
    assert '<canvas id="chart"' in html
    assert "recall" in html
