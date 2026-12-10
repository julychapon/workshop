"""Entraîne un modèle par jeu d'hyperparamètres, enregistre les résultats en JSON
et sauvegarde le meilleur modèle de la session pour l'API.

    python train.py                     # entraînement normal
    python train.py --bruit-labels 0.3  # simule des données corrompues (incident)
"""

import argparse
from pathlib import Path

from sklearn.model_selection import ParameterGrid

from monitoring_ml.config import Settings
from monitoring_ml.data import BreastCancerLoader, DataValidator, flip_labels, split_dataset
from monitoring_ml.registry import ModelStore
from monitoring_ml.results import BestRunSelector, JsonResultStore
from monitoring_ml.training import Evaluator, HyperparameterSearch, RandomForestFactory


def main(argv=None, settings: Settings = Settings()) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--results", type=Path, default=settings.results_path)
    parser.add_argument("--models", type=Path, default=settings.models_dir)
    parser.add_argument(
        "--bruit-labels", type=float, default=0.0,
        help="fraction des labels d'entraînement inversés, pour simuler un incident",
    )
    args = parser.parse_args(argv)

    dataset = BreastCancerLoader().load()
    DataValidator(expected_features=settings.expected_features).validate(dataset)
    train, test = split_dataset(dataset, settings.test_size, settings.seed)
    if args.bruit_labels:
        train = flip_labels(train, args.bruit_labels, settings.seed)

    search = HyperparameterSearch(RandomForestFactory(settings.seed), Evaluator())
    outcomes = search.run(
        train, test, list(ParameterGrid(settings.param_grid)),
        extra={"bruit_labels": args.bruit_labels},
    )
    JsonResultStore(args.results).append([run for run, _ in outcomes])

    best = BestRunSelector(settings.monitored_metric).select([run for run, _ in outcomes])
    best_model = next(model for run, model in outcomes if run is best)
    ModelStore(args.models).save(best_model, best)

    print(f"{len(outcomes)} entraînements ajoutés à {args.results}")
    print(f"meilleur run : {best.run_id} {best.params} -> {best.metrics}")


if __name__ == "__main__":
    main()
