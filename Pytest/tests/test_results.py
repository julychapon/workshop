"""Fichier de résultats JSON, parsing et choix du meilleur modèle, sauvegarde du modèle."""

import json

import numpy as np
import pytest

from monitoring_ml.registry import ModelStore
from monitoring_ml.results import BestRunSelector, JsonResultStore
from monitoring_ml.training import RandomForestFactory
from tests.conftest import make_run


def test_fichier_absent_donne_un_historique_vide(tmp_path):
    assert JsonResultStore(tmp_path / "absent.json").load() == []


def test_aller_retour_json(tmp_path, historique_sain):
    store = JsonResultStore(tmp_path / "res" / "runs.json")
    store.append(historique_sain)
    assert store.load() == historique_sain


def test_append_cumule_les_sessions(tmp_path, historique_sain, historique_degrade):
    store = JsonResultStore(tmp_path / "runs.json")
    store.append(historique_sain)
    store.append(historique_degrade)
    assert len(store.load()) == len(historique_sain) + len(historique_degrade)


def test_fichier_json_lisible_a_la_main(tmp_path, historique_sain):
    path = tmp_path / "runs.json"
    JsonResultStore(path).append(historique_sain)
    contenu = json.loads(path.read_text())
    assert contenu[0]["metrics"]["recall"] == 0.93


def test_json_corrompu_signale(tmp_path):
    path = tmp_path / "runs.json"
    path.write_text("{pas du json")
    with pytest.raises(json.JSONDecodeError):
        JsonResultStore(path).load()


def test_selection_du_meilleur(historique_sain):
    assert BestRunSelector("recall").select(historique_sain).run_id == "s2-00"


def test_egalite_departagee_par_le_f1():
    runs = [make_run("a", "s", recall=0.95, f1=0.80), make_run("b", "s", recall=0.95, f1=0.90)]
    assert BestRunSelector("recall").select(runs).run_id == "b"


def test_selection_sans_resultat():
    with pytest.raises(ValueError):
        BestRunSelector("recall").select([])


def test_selection_metrique_inconnue(historique_sain):
    with pytest.raises(KeyError):
        BestRunSelector("auc").select(historique_sain)


def test_modele_sauve_puis_recharge_predit_pareil(tmp_path, petit_dataset):
    model = RandomForestFactory(seed=0)(n_estimators=5)
    model.fit(petit_dataset.features, petit_dataset.labels)
    run = make_run("s1-00", "s1", recall=0.9)

    store = ModelStore(tmp_path)
    store.save(model, run)
    recharge, run_recharge = store.load()

    np.testing.assert_array_equal(
        recharge.predict(petit_dataset.features), model.predict(petit_dataset.features)
    )
    assert run_recharge == run


def test_charger_sans_modele_explique_quoi_faire(tmp_path):
    with pytest.raises(FileNotFoundError, match="train.py"):
        ModelStore(tmp_path).load()
