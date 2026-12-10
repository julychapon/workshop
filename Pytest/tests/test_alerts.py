"""Détection d'incident : règles d'alerte du monitoring."""

from monitoring_ml.alerts import AlertEngine, RegressionRule, ThresholdRule
from monitoring_ml.health import RequestMonitor
from tests.conftest import make_run


def test_aucune_alerte_sur_un_historique_sain(historique_sain):
    engine = AlertEngine([ThresholdRule("recall", 0.90), RegressionRule("recall", 0.05)])
    assert engine.evaluate(historique_sain) == []


def test_seuil_franchi_alerte_critique(historique_degrade):
    alerts = ThresholdRule("recall", 0.90).check(historique_degrade)
    assert len(alerts) == 1
    assert alerts[0].level == "critical"
    assert "s2" in alerts[0].message


def test_seuil_ne_regarde_que_la_derniere_session():
    """Une ancienne session mauvaise, corrigée depuis, ne doit plus alerter."""
    runs = [make_run("s1-00", "s1", recall=0.5, minute=0), make_run("s2-00", "s2", recall=0.95, minute=5)]
    assert ThresholdRule("recall", 0.90).check(runs) == []


def test_regression_entre_sessions(historique_degrade):
    alerts = RegressionRule("recall", 0.05).check(historique_degrade)
    assert len(alerts) == 1
    assert alerts[0].level == "warning"


def test_petite_baisse_toleree():
    runs = [make_run("s1-00", "s1", recall=0.95, minute=0), make_run("s2-00", "s2", recall=0.93, minute=5)]
    assert RegressionRule("recall", 0.05).check(runs) == []


def test_regression_ignoree_avec_une_seule_session():
    assert RegressionRule("recall", 0.05).check([make_run("s1-00", "s1", recall=0.1)]) == []


def test_historique_vide():
    engine = AlertEngine([ThresholdRule("recall", 0.90), RegressionRule("recall", 0.05)])
    assert engine.evaluate([]) == []


def test_moniteur_de_requetes():
    monitor = RequestMonitor()
    monitor.record(10.0, error=False)
    monitor.record(30.0, error=True)
    assert monitor.snapshot() == {
        "requests": 2, "errors": 1, "error_rate": 0.5, "mean_latency_ms": 20.0,
    }
