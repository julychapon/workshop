"""Partie 2 de la vidéo : pipeline de machine learning suivi avec MLflow.

Chaque run construit un pipeline (imputation, mise à l'échelle, modèle),
l'entraîne, mesure ses performances sur l'entraînement et la validation,
et enregistre le modèle dans MLflow.

    python -m sans_ngrok.pipeline
"""

import mlflow
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import RobustScaler, StandardScaler
from sklearn.svm import SVC

from commun.donnees import SEED, charger, decouper
from commun.metriques import evaluer
from commun.modeles import enregistrer
from commun.suivi import Suivi

EXPERIENCE = "Baseline-Models"


def build_pipeline(algo_ml, impute_num=None, scaler=None) -> Pipeline:
    # Breast Cancer n'a que des variables numériques : pas de branche catégorielle
    # comme dans la vidéo (données immobilières).
    preprocessing = make_pipeline(
        impute_num or SimpleImputer(strategy="median"),
        scaler or StandardScaler(),
    )
    return Pipeline(steps=[("preprocessing", preprocessing), ("classifier", algo_ml)])


# (nom du run, fabrique du pipeline)
RUNS = [
    ("random_forest_default", lambda: build_pipeline(RandomForestClassifier(random_state=SEED, n_jobs=-1))),
    ("random_forest2", lambda: build_pipeline(
        RandomForestClassifier(random_state=SEED, n_jobs=-1),
        impute_num=SimpleImputer(strategy="mean"),
        scaler=RobustScaler(),
    )),
    ("extra_trees", lambda: build_pipeline(ExtraTreesClassifier(random_state=SEED, n_jobs=-1))),
    ("svc", lambda: build_pipeline(SVC(random_state=SEED))),
]


def main(suivi: Suivi | None = None, runs=RUNS) -> list[str]:
    suivi = suivi or Suivi.par_defaut()
    d = decouper(*charger())
    suivi.experience(EXPERIENCE)
    # L'autolog garde les paramètres ; on enregistre le modèle nous-mêmes pour connaître son adresse.
    mlflow.sklearn.autolog(log_models=False)
    uris = []
    for nom, fabrique in runs:
        with mlflow.start_run(run_name=nom):
            model = fabrique()
            model.fit(d.x_train, d.y_train)
            for jeu, x, y in [("train", d.x_train, d.y_train), ("val", d.x_val, d.y_val)]:
                for metrique, valeur in evaluer(y, model.predict(x)).items():
                    mlflow.log_metric(f"{jeu}_{metrique}", valeur)
            uri = enregistrer(model, nom, d.x_train.head(3))
            uris.append(uri)
            print(f"{nom} -> modèle : {uri}")
    return uris


if __name__ == "__main__":
    main()
