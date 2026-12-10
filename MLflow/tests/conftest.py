import pytest

from commun.suivi import Suivi


@pytest.fixture
def suivi(tmp_path, monkeypatch):
    """Base MLflow isolée dans un dossier temporaire : les tests ne touchent pas aux vrais runs."""
    monkeypatch.delenv("MLFLOW_TRACKING_URI", raising=False)
    return Suivi(f"sqlite:///{tmp_path / 'mlflow.db'}", tmp_path / "artefacts")
