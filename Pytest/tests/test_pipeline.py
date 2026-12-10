"""Test de bout en bout : train.py écrit les résultats et le modèle, serve.py les sert."""

from dataclasses import replace

import pytest

import serve
import train
from monitoring_ml.config import Settings
from monitoring_ml.results import JsonResultStore


@pytest.fixture
def settings(tmp_path):
    # Grille réduite pour garder le test rapide ; chemins isolés dans tmp_path.
    return replace(
        Settings(),
        param_grid={"n_estimators": [10], "max_depth": [2, None]},
        results_path=tmp_path / "runs.json",
        models_dir=tmp_path / "models",
    )


@pytest.mark.integration
def test_entrainement_puis_api(settings, capsys):
    train.main([], settings=settings)

    runs = JsonResultStore(settings.results_path).load()
    assert len(runs) == 2
    assert (settings.models_dir / "best_model.joblib").exists()
    assert "meilleur run" in capsys.readouterr().out

    client = serve.build_app(settings).test_client()
    assert client.get("/health").get_json()["status"] == "ok"
    response = client.post("/predict", json={"features": [[0.0] * 30]})
    assert response.status_code == 200
