"""Vérifier qu'on peut enregistrer un run sur un serveur MLflow partagé (par exemple via ngrok).

    MLFLOW_TRACKING_URI=https://<adresse>.ngrok-free.dev python -m avec_ngrok.test_connexion

Le script crée (ou réutilise) l'expérience « test-connexion » sur le serveur,
y enregistre un run avec un paramètre, une métrique et un petit fichier,
puis relit le run pour vérifier que tout est bien arrivé.
"""

import argparse
import platform

import mlflow

from commun.suivi import Suivi, est_distant


def main(argv=None, suivi: Suivi | None = None) -> str:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--experience", default="test-connexion")
    args = parser.parse_args(argv)

    suivi = suivi or Suivi.par_defaut()
    print(f"Serveur MLflow : {suivi.tracking_uri}")
    if not est_distant(suivi.tracking_uri):
        print("Attention : MLFLOW_TRACKING_URI n'est pas défini, le run sera enregistré en local.")

    experiment_id = suivi.experience(args.experience)
    emplacement = mlflow.get_experiment(experiment_id).artifact_location
    if est_distant(suivi.tracking_uri) and emplacement.startswith("file:"):
        raise SystemExit(
            f"L'expérience « {args.experience} » range ses fichiers dans un dossier de la machine du serveur "
            f"({emplacement}) : impossible d'y écrire depuis ici. Choisir une autre expérience avec --experience."
        )

    with mlflow.start_run(run_name="test-connexion") as run:
        mlflow.log_param("machine", platform.system())
        mlflow.log_metric("test", 1.0)
        mlflow.log_text("Si ce fichier est visible dans l'interface, l'envoi des fichiers fonctionne.", "test.txt")

    relu = mlflow.get_run(run.info.run_id)
    fichiers = [f.path for f in mlflow.artifacts.list_artifacts(run_id=run.info.run_id)]
    assert relu.data.metrics.get("test") == 1.0, "la métrique n'a pas été relue"
    assert "test.txt" in fichiers, "le fichier n'a pas été envoyé"

    url = f"{suivi.tracking_uri.rstrip('/')}/#/experiments/{experiment_id}/runs/{run.info.run_id}"
    print("Connexion OK : paramètre, métrique et fichier enregistrés puis relus.")
    print(f"Voir le run : {url}")
    return run.info.run_id


if __name__ == "__main__":
    main()
