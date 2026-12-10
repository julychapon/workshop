import pytest

from avec_groq.client import Reponse
from commun.suivi import Suivi


class FauxClient:
    """Remplace l'API Groq : répond selon une règle fixe et garde la trace des appels."""

    def __init__(self, repondre=lambda messages: "malin"):
        self._repondre = repondre
        self.appels = []

    def completer(self, modele, messages, temperature):
        self.appels.append({"modele": modele, "messages": messages, "temperature": temperature})
        return Reponse(texte=self._repondre(messages), tokens_entree=100, tokens_sortie=2)


@pytest.fixture
def faux_client():
    return FauxClient()


@pytest.fixture
def suivi(tmp_path, monkeypatch):
    """Base MLflow isolée dans un dossier temporaire : les tests ne touchent pas aux vrais runs."""
    monkeypatch.delenv("MLFLOW_TRACKING_URI", raising=False)
    return Suivi(f"sqlite:///{tmp_path / 'mlflow.db'}", tmp_path / "artefacts")
