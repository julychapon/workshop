"""Tunnel ngrok, testé avec un faux service : aucun compte ni réseau nécessaire."""

import socket

import pytest

from avec_ngrok import tunnel


class FauxTunnel:
    def __init__(self):
        self.ouvert_sur = None
        self.ferme = False

    def ouvrir(self, port):
        self.ouvert_sur = port
        return "https://exemple.ngrok-free.app"

    def fermer(self):
        self.ferme = True


@pytest.fixture
def port_en_ecoute():
    """Un vrai port local qui écoute, à la place de mlflow ui."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        s.listen()
        yield s.getsockname()[1]


@pytest.fixture
def port_libre():
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def test_ouvre_le_tunnel_affiche_l_adresse_et_le_referme(port_en_ecoute, capsys):
    faux = FauxTunnel()
    url = tunnel.main(["--port", str(port_en_ecoute)], service=faux, attendre=lambda: None)
    assert url == "https://exemple.ngrok-free.app"
    assert faux.ouvert_sur == port_en_ecoute
    assert faux.ferme
    sortie = capsys.readouterr().out
    assert url in sortie and "sans mot de passe" in sortie


def test_ctrl_c_referme_le_tunnel(port_en_ecoute):
    faux = FauxTunnel()

    def ctrl_c():
        raise KeyboardInterrupt

    tunnel.main(["--port", str(port_en_ecoute)], service=faux, attendre=ctrl_c)
    assert faux.ferme


def test_refuse_si_mlflow_ui_n_est_pas_lance(port_libre):
    faux = FauxTunnel()
    with pytest.raises(SystemExit, match="mlflow ui"):
        tunnel.main(["--port", str(port_libre)], service=faux, attendre=lambda: None)
    assert faux.ouvert_sur is None


def test_authtoken_manquant_explique_ou_le_trouver(monkeypatch):
    monkeypatch.delenv("NGROK_AUTHTOKEN", raising=False)
    monkeypatch.setattr(tunnel, "charger_env", lambda: None)
    with pytest.raises(SystemExit, match="dashboard.ngrok.com"):
        tunnel.lire_authtoken()


def test_authtoken_lu_dans_l_environnement(monkeypatch):
    monkeypatch.setenv("NGROK_AUTHTOKEN", "jeton-de-test")
    monkeypatch.setattr(tunnel, "charger_env", lambda: None)
    assert tunnel.lire_authtoken() == "jeton-de-test"
