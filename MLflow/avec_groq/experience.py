"""Expérience MLflow avec Groq : un run par modèle LLM et par température.

Chaque run enregistre ses paramètres, ses métriques (qualité, latence,
tokens), le prompt, le détail des réponses et le modèle lui-même.

    python -m avec_groq.experience
    python -m avec_groq.experience --n-test 20 --modeles openai/gpt-oss-20b

Chaque tumeur évaluée = un appel à l'API Groq. Par défaut :
2 modèles x 2 températures x 40 tumeurs = 160 appels.
"""

import argparse
from pathlib import Path

import mlflow
import pandas as pd
from mlflow.models import infer_signature

from avec_groq.classifieur import CONSIGNE, VERSION_PROMPT, ClassifieurLLM, choisir_exemples
from avec_groq.client import ClientChat, client_depuis_env
from commun.donnees import SEED, charger, decouper
from commun.metriques import evaluer
from commun.suivi import Suivi

EXPERIENCE = "Groq-LLM-Classification"
MODELES = ["openai/gpt-oss-20b", "openai/gpt-oss-120b"]
TEMPERATURES = [0.0, 1.0]
DOSSIER_CODE = str(Path(__file__).resolve().parent)


def executer_run(classifieur: ClassifieurLLM, x: pd.DataFrame, y: pd.Series, n_exemples: int) -> str:
    details = classifieur.predire_detail(x)
    predictions = [1 if p.classe is None else p.classe for p in details]

    mlflow.log_params({
        "modele": classifieur.modele,
        "temperature": classifieur.temperature,
        "n_exemples": n_exemples,
        "n_test": len(x),
        "version_prompt": VERSION_PROMPT,
    })
    metriques = evaluer(y, predictions)
    metriques.update({
        "latence_moyenne_s": sum(p.latence_s for p in details) / len(details),
        "tokens_entree": sum(p.tokens_entree for p in details),
        "tokens_sortie": sum(p.tokens_sortie for p in details),
        "taux_reponses_invalides": sum(p.classe is None for p in details) / len(details),
    })
    mlflow.log_metrics(metriques)
    mlflow.log_text(CONSIGNE, "prompt.txt")
    mlflow.log_table(pd.DataFrame({
        "verite": y.tolist(),
        "prediction": predictions,
        "reponse_brute": [p.reponse_brute for p in details],
    }), "predictions.json")
    info = mlflow.pyfunc.log_model(
        name="model",
        python_model=classifieur,
        code_paths=[DOSSIER_CODE],
        signature=infer_signature(x.head(2), [0, 0]),
    )
    return info.model_uri


def main(argv=None, client: ClientChat | None = None, suivi: Suivi | None = None) -> list[str]:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--modeles", nargs="+", default=MODELES)
    parser.add_argument("--temperatures", nargs="+", type=float, default=TEMPERATURES)
    parser.add_argument("--n-test", type=int, default=40, help="nombre de tumeurs du jeu de test à classer")
    parser.add_argument("--n-exemples", type=int, default=6, help="exemples étiquetés donnés au LLM (0 = zero-shot)")
    args = parser.parse_args(argv)

    client = client or client_depuis_env()
    suivi = suivi or Suivi.par_defaut()
    # Trace chaque appel Groq dans l'onglet « Traces » de MLflow.
    mlflow.groq.autolog()

    d = decouper(*charger())
    exemples = choisir_exemples(d.x_train, d.y_train, args.n_exemples, SEED)
    x_eval = d.x_test.sample(min(args.n_test, len(d.x_test)), random_state=SEED)
    y_eval = d.y_test.loc[x_eval.index]

    suivi.experience(EXPERIENCE)
    uris = []
    for modele in args.modeles:
        for temperature in args.temperatures:
            nom = f"{modele.split('/')[-1]}_t{temperature:g}"
            with mlflow.start_run(run_name=nom):
                classifieur = ClassifieurLLM(modele, temperature, exemples, client)
                uri = executer_run(classifieur, x_eval, y_eval, args.n_exemples)
            uris.append(uri)
            print(f"{nom} -> modèle : {uri}")
    return uris


if __name__ == "__main__":
    main()
