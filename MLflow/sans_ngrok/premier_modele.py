"""Partie 1 de la vidéo : premières expériences MLflow.

Deux expériences, deux runs chacune. `mlflow.sklearn.autolog()` enregistre
automatiquement les paramètres et les métriques d'entraînement ; le modèle
est enregistré explicitement (voir commun/modeles.py).

    python -m sans_ngrok.premier_modele
"""

import mlflow
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier

from commun.donnees import SEED, charger, decouper
from commun.modeles import enregistrer
from commun.suivi import Suivi

# Expérience -> liste de (nom du run, fabrique du modèle)
EXPERIENCES = {
    "Reg_Logistic_Models": [
        ("reg_logistic_defaut", lambda: LogisticRegression()),
        # Avec 100 itérations, la régression logistique ne converge pas sur ces
        # mesures non normalisées : c'est l'occasion de comparer deux runs.
        ("reg_logistic_max_iter_5000", lambda: LogisticRegression(max_iter=5000)),
    ],
    "Decision_Tree_Models": [
        ("decision_tree_defaut", lambda: DecisionTreeClassifier(random_state=SEED)),
        ("decision_tree_max_depth3", lambda: DecisionTreeClassifier(random_state=SEED, max_depth=3)),
    ],
}


def main(suivi: Suivi | None = None) -> list[str]:
    suivi = suivi or Suivi.par_defaut()
    d = decouper(*charger())
    mlflow.sklearn.autolog(log_models=False)
    uris = []
    for experience, runs in EXPERIENCES.items():
        suivi.experience(experience)
        for nom, fabrique in runs:
            with mlflow.start_run(run_name=nom):
                model = fabrique()
                model.fit(d.x_train, d.y_train)
                uri = enregistrer(model, "model", d.x_train.head(3))
            uris.append(uri)
            print(f"{experience} / {nom} -> modèle : {uri}")
    return uris


if __name__ == "__main__":
    main()
