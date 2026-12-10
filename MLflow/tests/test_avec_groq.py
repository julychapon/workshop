import mlflow
import pandas as pd
import pytest

from avec_groq import experience
from avec_groq.classifieur import ClassifieurLLM, choisir_exemples, decrire, interpreter
from commun.donnees import charger, decouper
from tests.conftest import FauxClient


@pytest.mark.parametrize(
    "texte, attendu",
    [
        ("malin", 1),
        ("Bénin", 0),
        ("benin.", 0),
        ("La tumeur est maligne", 1),
        ("ça ressemble à bénin… mais au final : malin", 1),
        ("je ne sais pas", None),
        ("", None),
    ],
)
def test_interpreter_la_reponse(texte, attendu):
    assert interpreter(texte) == attendu


def test_choisir_exemples_equilibres():
    x, y = charger()
    exemples = choisir_exemples(x, y, n=6, seed=0)
    assert len(exemples) == 6
    assert sum(classe for _, classe in exemples) == 3
    assert choisir_exemples(x, y, n=0, seed=0) == []


def test_messages_few_shot():
    x, _ = charger()
    clf = ClassifieurLLM("m", 0.0, [(x.iloc[0].to_dict(), 1), (x.iloc[1].to_dict(), 0)], FauxClient())
    msgs = clf.messages(x.iloc[2])
    assert [m["role"] for m in msgs] == ["system", "user", "assistant", "user", "assistant", "user"]
    assert msgs[2]["content"] == "malin" and msgs[4]["content"] == "bénin"
    assert msgs[-1]["content"] == decrire(x.iloc[2])
    assert "mean radius" in msgs[-1]["content"]


def test_reponse_inexploitable_comptee_comme_maligne():
    x, _ = charger()
    clf = ClassifieurLLM("m", 0.0, [], FauxClient(lambda msgs: "aucune idée"))
    assert clf.predict(None, x.head(3)) == [1, 1, 1]


def test_le_client_n_est_pas_enregistre_avec_le_modele():
    clf = ClassifieurLLM("m", 0.0, [], FauxClient())
    assert clf.__getstate__()["_client"] is None


def test_experience_un_run_par_modele_et_temperature(suivi):
    client = FauxClient(lambda msgs: "malin")
    uris = experience.main(
        ["--modeles", "a/m1", "b/m2", "--temperatures", "0", "1", "--n-test", "5", "--n-exemples", "2"],
        client=client, suivi=suivi,
    )
    assert len(uris) == 4
    assert len(client.appels) == 4 * 5
    assert {a["temperature"] for a in client.appels} == {0.0, 1.0}

    runs = mlflow.search_runs(experiment_names=[experience.EXPERIENCE], output_format="list")
    assert len(runs) == 4
    run = runs[0]
    assert run.data.params["n_test"] == "5"
    assert run.data.metrics["recall"] == 1.0  # tout prédit malin
    assert run.data.metrics["tokens_entree"] == 500
    assert run.data.metrics["taux_reponses_invalides"] == 0.0


def test_modele_enregistre_rechargeable(suivi, monkeypatch):
    """Le modèle LLM se recharge depuis MLflow ; au chargement, le client vient de l'environnement."""
    client = FauxClient(lambda msgs: "bénin")
    uris = experience.main(["--modeles", "a/m1", "--temperatures", "0", "--n-test", "2", "--n-exemples", "0"],
                           client=client, suivi=suivi)
    monkeypatch.setattr("avec_groq.classifieur.client_depuis_env", lambda: client)
    model = mlflow.pyfunc.load_model(uris[0])
    x = decouper(*charger()).x_test.head(3)
    assert list(model.predict(x)) == [0, 0, 0]
