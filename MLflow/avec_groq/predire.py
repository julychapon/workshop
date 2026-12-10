"""Recharger un classifieur LLM enregistré dans MLflow et prédire.

    python -m avec_groq.predire --model-uri models:/m-<id> --n 10

Le modèle rechargé appelle Groq : il faut GROQ_API_KEY dans MLflow/.env.
"""

import argparse

import mlflow

from commun.donnees import SEED, charger, decouper
from commun.metriques import evaluer
from commun.suivi import Suivi


def main(argv=None, suivi: Suivi | None = None) -> dict:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model-uri", required=True)
    parser.add_argument("--n", type=int, default=10, help="nombre de tumeurs à classer (= appels Groq)")
    args = parser.parse_args(argv)

    (suivi or Suivi.par_defaut()).experience("Groq-LLM-Classification")
    model = mlflow.pyfunc.load_model(args.model_uri)
    d = decouper(*charger())
    x = d.x_test.sample(min(args.n, len(d.x_test)), random_state=SEED + 1)
    metriques = evaluer(d.y_test.loc[x.index], model.predict(x))
    print(f"{len(x)} tumeurs : {metriques}")
    return metriques


if __name__ == "__main__":
    main()
