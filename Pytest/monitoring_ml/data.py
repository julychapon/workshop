"""Chargement, validation et préparation des données."""

from dataclasses import dataclass
from typing import Protocol

import numpy as np
from sklearn.model_selection import train_test_split


@dataclass(frozen=True)
class Dataset:
    features: np.ndarray
    labels: np.ndarray


class DatasetLoader(Protocol):
    def load(self) -> Dataset: ...


class BreastCancerLoader:
    """Jeu de données Wisconsin Breast Cancer, fourni avec scikit-learn (aucun téléchargement)."""

    def load(self) -> Dataset:
        from sklearn.datasets import load_breast_cancer

        raw = load_breast_cancer()
        # scikit-learn code 0 = malin et 1 = bénin. On inverse pour que la classe
        # positive, celle que mesure le rappel suivi, soit la tumeur maligne.
        return Dataset(features=raw.data, labels=1 - raw.target)


class DataValidationError(ValueError):
    """Le jeu de données ne respecte pas les règles de validation."""


class DataValidator:
    """Règles de validation d'un jeu de données avant entraînement."""

    def __init__(self, expected_features: int, min_rows: int = 50, allowed_labels=(0, 1)):
        self._expected_features = expected_features
        self._min_rows = min_rows
        self._allowed_labels = set(allowed_labels)

    def validate(self, dataset: Dataset) -> None:
        errors = []
        x, y = dataset.features, dataset.labels
        if x.ndim != 2:
            raise DataValidationError(f"les features doivent être en 2D, reçu {x.ndim}D")
        if x.shape[0] != y.shape[0]:
            errors.append(f"{x.shape[0]} lignes de features pour {y.shape[0]} labels")
        if x.shape[1] != self._expected_features:
            errors.append(f"{x.shape[1]} colonnes au lieu de {self._expected_features}")
        if x.shape[0] < self._min_rows:
            errors.append(f"{x.shape[0]} lignes, minimum {self._min_rows}")
        if not np.isfinite(x).all():
            errors.append("valeurs manquantes ou infinies dans les features")
        labels = set(np.unique(y).tolist())
        if not labels <= self._allowed_labels:
            errors.append(f"labels inattendus : {sorted(labels - self._allowed_labels)}")
        if len(labels) < 2:
            errors.append("une seule classe présente")
        if errors:
            raise DataValidationError(" ; ".join(errors))


def split_dataset(dataset: Dataset, test_size: float, seed: int) -> tuple[Dataset, Dataset]:
    x_train, x_test, y_train, y_test = train_test_split(
        dataset.features,
        dataset.labels,
        test_size=test_size,
        random_state=seed,
        stratify=dataset.labels,
    )
    return Dataset(x_train, y_train), Dataset(x_test, y_test)


def flip_labels(dataset: Dataset, fraction: float, seed: int) -> Dataset:
    """Inverse une fraction des labels : simule des données d'entraînement dégradées (incident)."""
    if not 0 <= fraction <= 1:
        raise ValueError("fraction doit être entre 0 et 1")
    rng = np.random.default_rng(seed)
    labels = dataset.labels.copy()
    count = int(round(fraction * len(labels)))
    idx = rng.choice(len(labels), size=count, replace=False)
    labels[idx] = 1 - labels[idx]
    return Dataset(dataset.features, labels)
