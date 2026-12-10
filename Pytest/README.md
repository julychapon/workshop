# Story 3 — Testing & Monitoring

Optimisation des hyperparamètres d'un modèle de classification, mise en API du
meilleur modèle, dashboard de monitoring avec alertes, et tests automatisés avec
**pytest**.

## Le problème

Jeu de données *Wisconsin Breast Cancer* (fourni avec scikit-learn, aucun
téléchargement) : prédire si une tumeur est maligne ou bénigne à partir de 30
mesures. Modèle : `RandomForestClassifier`.

**Métrique suivie : le rappel (recall).** Rater une tumeur maligne (faux
négatif) est bien plus grave qu'une fausse alerte, qui sera levée par un examen
complémentaire. Le F1 sert à départager deux modèles de même rappel.

## Organisation

```
Pytest/
├── train.py              # entraîne la grille d'hyperparamètres → results/runs.json + models/
├── serve.py              # API Flask + dashboard
├── monitoring_ml/
│   ├── config.py         # tous les réglages (métrique, seuils, grille)
│   ├── data.py           # chargement, règles de validation, split, simulation d'incident
│   ├── training.py       # entraînement par jeu d'hyperparamètres, évaluation
│   ├── results.py        # fichier JSON de résultats, parsing, choix du meilleur
│   ├── registry.py       # sauvegarde / chargement du modèle servi
│   ├── alerts.py         # règles d'alerte (seuil, régression)
│   ├── health.py         # santé de l'API (requêtes, erreurs, latence)
│   ├── api.py            # routes Flask
│   └── templates/dashboard.html
└── tests/                # 50 tests pytest
```

Chaque module a une seule responsabilité ; les dépendances (fabrique de modèle,
stockage des résultats, règles d'alerte…) sont injectées, ce qui permet de les
remplacer par des mocks dans les tests. `train.py` et `serve.py` sont les seuls
endroits où les pièces sont assemblées.

## Installation de l'environnement

Python 3.11 ou plus récent.

```bash
cd Pytest
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Utilisation

1. Entraîner les 9 combinaisons d'hyperparamètres (`n_estimators` × `max_depth`).
   Chaque lancement est une **session** ajoutée à `results/runs.json`, et le
   meilleur modèle de la session est sauvegardé dans `models/` :

   ```bash
   python train.py
   ```

2. Lancer l'API et le dashboard :

   ```bash
   python serve.py
   ```

   - Dashboard : <http://127.0.0.1:5000/dashboard>
   - Santé : `GET /health`
   - Historique + alertes en JSON : `GET /api/runs`
   - Prédiction :

     ```bash
     curl -X POST http://127.0.0.1:5000/predict -H 'Content-Type: application/json' \
          -d '{"features": [[17.99,10.38,122.8,1001,0.1184,0.2776,0.3001,0.1471,0.2419,0.07871,1.095,0.9053,8.589,153.4,0.006399,0.04904,0.05373,0.01587,0.03003,0.006193,25.38,17.33,184.6,2019,0.1622,0.6656,0.7119,0.2654,0.4601,0.1189]]}'
     ```

### Scénario d'incident : détection puis correction

1. `python train.py` — session de référence.
2. `python train.py --bruit-labels 0.3` — 30 % des labels d'entraînement sont
   inversés, ce qui simule une chaîne de données corrompue.
3. Redémarrer `serve.py` et ouvrir le dashboard : la courbe chute et les
   alertes **seuil** (critique) et **régression** (avertissement) apparaissent.
4. Correction : réentraîner sur des données saines avec `python train.py`, puis
   redémarrer `serve.py`. Les alertes ne portent que sur la dernière session,
   elles disparaissent.

Seuils réglables dans `monitoring_ml/config.py` : rappel minimal 0,90, baisse
tolérée 0,05 entre deux sessions.

### Données personnelles (RGPD)

Les mesures envoyées à `/predict` sont des données de santé : elles ne sont
**jamais journalisées**. L'API ne trace que le nombre de lignes, la latence et
les erreurs. Un test le vérifie (`test_les_donnees_ne_sont_pas_journalisees`).

## Tests

```bash
pytest                         # tous les tests
pytest -m "not integration"    # tests unitaires seulement
pytest -m integration          # test de bout en bout (entraînement réel + API)
pytest --cov=monitoring_ml --cov-report=term-missing   # couverture
pytest -v tests/test_api.py    # un seul fichier, en détail
```

| Fichier | Ce qui est testé | Techniques |
|---|---|---|
| `test_data.py` | règles de validation du jeu de données, split stratifié, simulation de bruit | fixtures, `parametrize`, `pytest.raises` |
| `test_training.py` | métriques sur des valeurs connues, orchestration de la recherche, niveau minimal du modèle, reproductibilité | `MagicMock` à la place du modèle, horloge simulée |
| `test_results.py` | fichier JSON (aller-retour, cumul, fichier corrompu), choix du meilleur, sauvegarde du modèle | `tmp_path` |
| `test_alerts.py` | règles seuil et régression, santé de l'API | historiques sains / dégradés en fixtures |
| `test_api.py` | routes Flask, rejet des requêtes invalides, comptage des erreurs, absence de données dans les logs | client de test Flask, `caplog` |
| `test_pipeline.py` | `train.py` puis `serve.py` de bout en bout | marqueur `integration` |

## Intégration continue

`.github/workflows/pytest.yml` (à la racine du dépôt) lance les tests à chaque
push ou pull request qui touche `Pytest/` : installation de l'environnement,
tests unitaires avec couverture, puis test de bout en bout.

## Compétences visées

- **C11** — monitoring : métrique suivie dans le temps, dashboard, alertes.
- **C12** — tests automatisés : validation des données, préparation,
  entraînement, évaluation et validation du modèle, CI.
- **C20** — surveillance de l'application : santé de l'API, journalisation
  sans données personnelles, détection automatique d'incident.
