"""Envoi des runs vers un serveur MLflow partagé."""

import mlflow
import pytest

from avec_ngrok import test_connexion
from commun.suivi import Suivi, est_distant


def test_adresse_distante_reconnue():
    assert est_distant("https://exemple.ngrok-free.dev")
    assert est_distant("http://127.0.0.1:5000")
    assert not est_distant("sqlite:///mlflow.db")


def test_variable_d_environnement_prise_en_compte(monkeypatch):
    monkeypatch.setenv("MLFLOW_TRACKING_URI", "https://exemple.ngrok-free.dev")
    assert Suivi.par_defaut().tracking_uri == "https://exemple.ngrok-free.dev"


def test_sans_variable_base_locale(monkeypatch):
    monkeypatch.delenv("MLFLOW_TRACKING_URI", raising=False)
    assert Suivi.par_defaut().tracking_uri.startswith("sqlite:///")


def test_serveur_distant_choisit_l_emplacement_des_fichiers(monkeypatch, tmp_path):
    """Sur un serveur distant, on ne lui impose pas un dossier de notre machine."""
    crees = {}
    monkeypatch.setattr(mlflow, "set_tracking_uri", lambda uri: None)
    monkeypatch.setattr(mlflow, "set_experiment", lambda nom: None)
    monkeypatch.setattr(mlflow, "get_experiment_by_name",
                        lambda nom: type("E", (), {"experiment_id": "7"})() if nom in crees else None)
    monkeypatch.setattr(mlflow, "create_experiment",
                        lambda nom, artifact_location=None: crees.setdefault(nom, artifact_location))

    Suivi("https://exemple.ngrok-free.dev", tmp_path).experience("partage")
    assert crees["partage"] is None


def test_connexion_enregistre_et_relit_un_run(suivi, capsys):
    run_id = test_connexion.main([], suivi)
    run = mlflow.get_run(run_id)
    assert run.data.metrics["test"] == 1.0
    assert "Connexion OK" in capsys.readouterr().out


def test_refuse_une_experience_rangee_sur_le_disque_du_serveur(tmp_path, monkeypatch):
    suivi = Suivi("https://exemple.ngrok-free.dev", tmp_path)
    monkeypatch.setattr(suivi, "experience", lambda nom: "1")
    monkeypatch.setattr(mlflow, "get_experiment",
                        lambda i: type("E", (), {"artifact_location": "file:c:/Users/x/mlruns/1"})())
    with pytest.raises(SystemExit, match="autre expérience"):
        test_connexion.main(["--experience", "my-experiment"], suivi)
