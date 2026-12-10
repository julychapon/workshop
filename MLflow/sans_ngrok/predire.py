"""Partie 3 de la vidéo : recharger un modèle enregistré dans MLflow et prédire.

    python -m sans_ngrok.predire --model-uri runs:/<run_id>/model
    python -m sans_ngrok.predire --model-uri models:/m-<id>

L'adresse du modèle est affichée par les scripts d'entraînement, et visible
dans l'interface MLflow (onglet « Artifacts » ou « Models » du run).
"""

import argparse

import mlflow

from commun.donnees import charger, decouper
from commun.metriques import evaluer
from commun.suivi import Suivi


def main(argv=None, suivi: Suivi | None = None) -> dict:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model-uri", required=True)
    args = parser.parse_args(argv)

    (suivi or Suivi.par_defaut()).experience("Baseline-Models")
    model = mlflow.pyfunc.load_model(args.model_uri)
    d = decouper(*charger())
    metriques = evaluer(d.y_test, model.predict(d.x_test))
    print(f"jeu de test ({len(d.y_test)} tumeurs) : {metriques}")
    return metriques


if __name__ == "__main__":
    main()
