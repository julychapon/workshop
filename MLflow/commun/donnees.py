"""Jeu de données Breast Cancer et découpage train / validation / test.

https://scikit-learn.org/1.5/modules/generated/sklearn.datasets.load_breast_cancer.html
569 tumeurs, 30 mesures calculées sur l'image d'une biopsie, 2 classes.
"""

from dataclasses import dataclass

import pandas as pd
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split

SEED = 4321
CIBLE = "malin"


@dataclass(frozen=True)
class Decoupage:
    x_train: pd.DataFrame
    y_train: pd.Series
    x_val: pd.DataFrame
    y_val: pd.Series
    x_test: pd.DataFrame
    y_test: pd.Series


def charger() -> tuple[pd.DataFrame, pd.Series]:
    brut = load_breast_cancer(as_frame=True)
    # scikit-learn code 0 = malin et 1 = bénin. On inverse pour que la classe
    # positive, celle que mesurent precision et recall, soit la tumeur maligne.
    y = (1 - brut.target).rename(CIBLE)
    return brut.data, y


def decouper(x: pd.DataFrame, y: pd.Series, seed: int = SEED) -> Decoupage:
    """60 % entraînement, 20 % validation, 20 % test, comme dans la vidéo, en gardant les proportions de classes."""
    x_train, x_reste, y_train, y_reste = train_test_split(
        x, y, test_size=0.4, random_state=seed, stratify=y
    )
    x_val, x_test, y_val, y_test = train_test_split(
        x_reste, y_reste, test_size=0.5, random_state=seed, stratify=y_reste
    )
    return Decoupage(x_train, y_train, x_val, y_val, x_test, y_test)
