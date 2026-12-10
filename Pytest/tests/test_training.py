"""Entraînement, évaluation et validation du modèle."""

from unittest.mock import MagicMock

import numpy as np
import pytest

from monitoring_ml.data import split_dataset
from monitoring_ml.training import Evaluator, HyperparameterSearch, RandomForestFactory


def test_evaluator_predictions_parfaites():
    y = np.array([0, 1, 1, 0])
    assert Evaluator().evaluate(y, y) == {"accuracy": 1.0, "precision": 1.0, "recall": 1.0, "f1": 1.0}


def test_evaluator_valeurs_connues():
    y_true = np.array([1, 1, 1, 1, 0, 0])
    y_pred = np.array([1, 1, 0, 0, 0, 1])
    metrics = Evaluator().evaluate(y_true, y_pred)
    assert metrics["recall"] == pytest.approx(0.5)       # 2 vrais positifs sur 4
    assert metrics["precision"] == pytest.approx(2 / 3)  # 2 sur 3 prédits positifs
    assert metrics["accuracy"] == pytest.approx(0.5)


def test_evaluator_sans_positif_predit_ne_plante_pas():
    metrics = Evaluator().evaluate(np.array([1, 0]), np.array([0, 0]))
    assert metrics["precision"] == 0.0


def test_search_un_resultat_par_jeu_d_hyperparametres(petit_dataset, fake_clock):
    """Mock de la fabrique : on vérifie l'orchestration sans entraîner de vrai modèle."""
    faux_modele = MagicMock()
    faux_modele.predict.side_effect = lambda x: np.ones(len(x), dtype=int)
    fabrique = MagicMock(return_value=faux_modele)
    grid = [{"max_depth": 2}, {"max_depth": 4}, {"max_depth": None}]

    outcomes = HyperparameterSearch(fabrique, Evaluator(), clock=fake_clock).run(
        petit_dataset, petit_dataset, grid
    )

    assert len(outcomes) == 3
    assert [call.kwargs for call in fabrique.call_args_list] == grid
    assert faux_modele.fit.call_count == 3
    runs = [run for run, _ in outcomes]
    assert len({r.run_id for r in runs}) == 3
    assert len({r.session_id for r in runs}) == 1
    assert all(r.metrics["recall"] == 1.0 for r in runs)  # tout prédit positif


def test_un_vrai_modele_atteint_un_niveau_minimal(petit_dataset):
    """Test de validation du modèle : sur des données séparables, il doit bien apprendre."""
    train, test = split_dataset(petit_dataset, test_size=0.25, seed=0)
    outcomes = HyperparameterSearch(RandomForestFactory(seed=0), Evaluator()).run(
        train, test, [{"n_estimators": 20, "max_depth": 4}]
    )
    run, _ = outcomes[0]
    assert run.metrics["accuracy"] >= 0.85
    assert run.metrics["recall"] >= 0.85


def test_entrainement_reproductible(petit_dataset):
    train, test = split_dataset(petit_dataset, test_size=0.25, seed=0)
    search = HyperparameterSearch(RandomForestFactory(seed=0), Evaluator())
    a = search.run(train, test, [{"n_estimators": 10}])[0][0]
    b = search.run(train, test, [{"n_estimators": 10}])[0][0]
    assert a.metrics == b.metrics
