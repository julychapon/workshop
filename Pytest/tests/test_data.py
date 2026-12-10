"""Règles de validation du jeu de données et étapes de préparation."""

import numpy as np
import pytest

from monitoring_ml.data import (
    BreastCancerLoader,
    Dataset,
    DataValidationError,
    DataValidator,
    flip_labels,
    split_dataset,
)
from tests.conftest import N_FEATURES


@pytest.fixture
def validator():
    return DataValidator(expected_features=N_FEATURES, min_rows=50)


def test_un_jeu_valide_passe(validator, petit_dataset):
    validator.validate(petit_dataset)  # ne lève rien


def test_valeur_manquante_rejetee(validator, petit_dataset):
    x = petit_dataset.features.copy()
    x[3, 1] = np.nan
    with pytest.raises(DataValidationError, match="manquantes"):
        validator.validate(Dataset(x, petit_dataset.labels))


@pytest.mark.parametrize(
    "transform, message",
    [
        (lambda d: Dataset(d.features[:, :-1], d.labels), "colonnes"),
        (lambda d: Dataset(d.features, d.labels[:-1]), "labels"),
        (lambda d: Dataset(d.features[:10], d.labels[:10]), "minimum"),
        (lambda d: Dataset(d.features, np.zeros_like(d.labels)), "une seule classe"),
        (lambda d: Dataset(d.features, d.labels + 1), "labels inattendus"),
    ],
    ids=["colonnes", "lignes-incoherentes", "trop-petit", "une-classe", "labels-hors-domaine"],
)
def test_regles_de_validation(validator, petit_dataset, transform, message):
    with pytest.raises(DataValidationError, match=message):
        validator.validate(transform(petit_dataset))


def test_jeu_reel_conforme():
    """Le jeu Breast Cancer respecte le contrat attendu par le pipeline (30 features, 0/1)."""
    DataValidator(expected_features=30).validate(BreastCancerLoader().load())


def test_split_stratifie_et_sans_perte(petit_dataset):
    train, test = split_dataset(petit_dataset, test_size=0.25, seed=0)
    assert len(train.labels) + len(test.labels) == len(petit_dataset.labels)
    assert len(test.labels) == 50
    # Stratification : même proportion de classe 1 des deux côtés (à 5 points près).
    assert abs(train.labels.mean() - test.labels.mean()) < 0.05


def test_flip_labels_inverse_la_bonne_proportion(petit_dataset):
    bruite = flip_labels(petit_dataset, fraction=0.3, seed=0)
    changes = (bruite.labels != petit_dataset.labels).sum()
    assert changes == 60


def test_flip_labels_ne_modifie_pas_l_original(petit_dataset):
    avant = petit_dataset.labels.copy()
    flip_labels(petit_dataset, fraction=0.5, seed=0)
    np.testing.assert_array_equal(petit_dataset.labels, avant)


def test_flip_labels_refuse_une_fraction_invalide(petit_dataset):
    with pytest.raises(ValueError):
        flip_labels(petit_dataset, fraction=1.5, seed=0)
