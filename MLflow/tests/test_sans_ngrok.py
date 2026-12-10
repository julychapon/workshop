import mlflow
from sklearn.linear_model import LogisticRegression

from sans_ngrok import pipeline, predire, premier_modele


def test_build_pipeline_apprend():
    from commun.donnees import charger, decouper

    d = decouper(*charger())
    model = pipeline.build_pipeline(LogisticRegression(max_iter=1000))
    model.fit(d.x_train, d.y_train)
    assert model.score(d.x_val, d.y_val) > 0.9


def test_premier_modele_cree_deux_experiences(suivi):
    uris = premier_modele.main(suivi)
    assert len(uris) == 4
    noms = {e.name for e in mlflow.search_experiments()}
    assert {"Reg_Logistic_Models", "Decision_Tree_Models"} <= noms


def test_premier_modele_arbre_rechargeable(suivi):
    """Un arbre de décision enregistré doit pouvoir être rechargé (format skops, types déclarés)."""
    uris = premier_modele.main(suivi)
    metriques = predire.main(["--model-uri", uris[-1]], suivi)
    assert metriques["accuracy"] > 0.85


def test_pipeline_enregistre_metriques_et_modele_rechargeable(suivi):
    uris = pipeline.main(suivi, runs=pipeline.RUNS[:1])
    run = mlflow.search_runs(experiment_names=[pipeline.EXPERIENCE], output_format="list")[0]
    assert {"train_recall", "val_recall", "val_f1"} <= set(run.data.metrics)

    metriques = predire.main(["--model-uri", uris[0]], suivi)
    assert metriques["accuracy"] > 0.9
