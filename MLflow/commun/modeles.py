"""Enregistrement des modèles scikit-learn dans MLflow.

Depuis MLflow 3, les modèles scikit-learn sont sauvegardés au format `skops`,
qui refuse de recharger des types jugés risqués s'ils n'ont pas été déclarés.
Les arbres (DecisionTree, RandomForest, ExtraTrees) en font partie. Ces modèles
sont entraînés ici même : on peut donc les déclarer de confiance.
L'autolog ne permet pas cette déclaration, d'où l'enregistrement explicite.
"""

import mlflow

TYPES_DE_CONFIANCE = ["numpy.dtype", "sklearn.tree._tree.Tree"]


def enregistrer(model, nom: str, exemple) -> str:
    info = mlflow.sklearn.log_model(
        model, name=nom, input_example=exemple, skops_trusted_types=TYPES_DE_CONFIANCE
    )
    return info.model_uri
