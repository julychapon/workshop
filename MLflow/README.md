# Workshop MLflow : sans et avec ngrok

Reproduction du tutoriel vidéo *Comment créer et gérer efficacement des
modèles de Machine Learning avec MLflow*
([vidéo](https://www.youtube.com/watch?v=VuS2kaqMrf4),
[code d'origine](https://github.com/JosueAfouda/MLflow)).

On reprend les étapes de la vidéo : définir une expérience, y ajouter des
runs, les comparer dans l'interface MLflow, puis recharger un modèle
enregistré pour prédire. Le travail existe en deux versions :

- **sans ngrok** : l'interface MLflow est ouverte en local, sur
  <http://127.0.0.1:5000> ;
- **avec ngrok** : comme dans la vidéo, un tunnel ngrok rend l'interface
  accessible par une adresse publique. C'est indispensable quand MLflow tourne
  sur une machine distante, comme Google Colab.

## Jeu de données

[`load_breast_cancer`](https://scikit-learn.org/1.5/modules/generated/sklearn.datasets.load_breast_cancer.html)
de scikit-learn : 569 tumeurs, 30 mesures chacune, classe maligne ou bénigne.
Le jeu est fourni avec scikit-learn, il n'y a rien à télécharger.

- La classe positive (1) est la tumeur **maligne**. scikit-learn code
  l'inverse ; on le retourne dans `commun/donnees.py`.
- Le découpage est le même que dans la vidéo : 60 % pour l'entraînement, 20 %
  pour la validation et 20 % pour le test.
- Les métriques sont `accuracy`, `precision`, `recall` et `f1`. Le **recall**
  est la plus importante : c'est la part des tumeurs malignes détectées.

## Organisation

```
MLflow/
├── commun/        # données, métriques, rangement des runs, enregistrement des modèles, lecture du .env
├── sans_ngrok/
│   ├── premier_modele.py   # partie 1 : 2 expériences × 2 runs
│   ├── pipeline.py         # partie 2 : pipelines (imputation, scaler, modèle), métriques train/val
│   └── predire.py          # partie 3 : recharger un modèle et prédire
├── avec_ngrok/
│   ├── tunnel.py           # ouvre un tunnel ngrok vers l'interface MLflow
│   └── test_connexion.py   # vérifie qu'on peut enregistrer un run sur un serveur partagé
└── tests/                  # pytest, avec un faux tunnel (ni compte ngrok, ni réseau)
```

Les runs sont rangés dans `mlflow.db` et les modèles dans `mlartifacts/`.
Ces deux emplacements sont ignorés par git.

## Installation

```bash
cd MLflow
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Toutes les commandes ci-dessous se lancent **depuis le dossier `MLflow/`**,
avec l'environnement activé. Il faut deux terminaux : un pour l'interface
MLflow, un pour les scripts.

## Version 1 : sans ngrok

1. Entraîner et enregistrer les modèles :

   ```bash
   python -m sans_ngrok.premier_modele
   python -m sans_ngrok.pipeline
   ```

2. Ouvrir l'interface :

   ```bash
   mlflow ui --backend-store-uri sqlite:///mlflow.db
   ```

   Aller sur <http://127.0.0.1:5000>. MLflow 3 s'ouvre sur une page d'accueil
   en mode **GenAI**, qui ne montre pas ces expériences. Cliquer sur
   **Model training** en haut à gauche, puis sur **Experiments**.

   - Ouvrir une expérience, puis un run : on y trouve les paramètres, les
     métriques et les artefacts (dont le modèle).
   - Cocher plusieurs runs puis cliquer sur **Compare** pour les comparer.

3. Recharger un modèle et prédire sur le jeu de test. Les scripts affichent
   l'adresse de chaque modèle, sous la forme `models:/m-…` :

   ```bash
   python -m sans_ngrok.predire --model-uri <adresse affichée>
   ```

## Version 2 : avec ngrok

1. Créer un compte gratuit sur <https://ngrok.com>, puis copier son
   *authtoken* depuis
   <https://dashboard.ngrok.com/get-started/your-authtoken> :

   ```bash
   cp .env.example .env
   ```

   Puis remplir `NGROK_AUTHTOKEN=` dans `.env`, qui n'est jamais committé. Le
   token écrit en clair dans le code de la vidéo est celui de son auteur : ne
   pas le réutiliser.

2. Lancer `mlflow ui` en autorisant les adresses ngrok :

   ```bash
   mlflow ui --backend-store-uri sqlite:///mlflow.db \
     --allowed-hosts "localhost:*,127.0.0.1:*,*.ngrok-free.dev,*.ngrok-free.app" \
     --cors-allowed-origins "https://*.ngrok-free.dev,https://*.ngrok-free.app"
   ```

   MLflow 3 a deux protections qui bloquent l'accès par ngrok tant qu'on ne
   les règle pas :

   | Option | Sans elle | Rôle |
   |---|---|---|
   | `--allowed-hosts` | page *Invalid Host header - possible DNS rebinding attack detected* | n'accepter que les requêtes adressées à ces noms d'hôte |
   | `--cors-allowed-origins` | l'interface s'affiche, mais la liste des runs indique *Request error INTERNAL_ERROR* | n'accepter les requêtes qui modifient ou recherchent (POST) que depuis ces sites |

   `--allowed-hosts` remplace la liste par défaut, d'où la présence de
   `localhost` et `127.0.0.1` à côté des domaines ngrok. `localhost` reste
   toujours autorisé pour `--cors-allowed-origins`.

3. Dans l'autre terminal :

   ```bash
   python -m avec_ngrok.tunnel
   ```

   Le script affiche une adresse `https://….ngrok-free.app`. Elle donne
   accès à la même interface MLflow, depuis n'importe quel appareil, par
   exemple un téléphone en 4G. Au premier lancement, pyngrok télécharge le
   programme ngrok.

4. **Ctrl+C** pour fermer le tunnel.

> **Attention** : tant que le tunnel est ouvert, n'importe qui disposant de
> l'adresse peut voir, modifier ou supprimer les runs. Il n'y a pas de mot de
> passe. Fermer le tunnel dès qu'on a fini.

### Travailler sur le serveur MLflow de quelqu'un d'autre

Quand un collègue partage son interface MLflow par ngrok, on peut envoyer ses
propres runs sur son serveur. Il suffit de définir `MLFLOW_TRACKING_URI` avec
son adresse, sans le `/#/experiments` final.

1. Tester la connexion. Le script enregistre un run dans l'expérience
   `test-connexion`, puis le relit :

   ```bash
   MLFLOW_TRACKING_URI=https://<adresse>.ngrok-free.dev python -m avec_ngrok.test_connexion
   ```

2. Lancer les vrais scripts de la même façon :

   ```bash
   MLFLOW_TRACKING_URI=https://<adresse>.ngrok-free.dev python -m sans_ngrok.pipeline
   ```

Sur un serveur distant, les fichiers des runs (modèles, artefacts) sont
confiés au serveur. Les expériences dont l'emplacement commence par `file:`
pointent vers un dossier de la machine du serveur : on ne peut pas y écrire
depuis une autre machine. Le script de test le détecte et demande d'en
choisir une autre avec `--experience`.

### Dans Google Colab, comme dans la vidéo

Colab n'a pas de `localhost` accessible depuis notre navigateur, c'est
pourquoi la vidéo passe par ngrok. Dans une cellule :

```python
!pip install mlflow pyngrok
from pyngrok import ngrok
ngrok.set_auth_token("<ton authtoken>")
print(ngrok.connect(addr="5000", proto="http").public_url)
!mlflow ui --port 5000
```

## Tests

```bash
pytest
```

Les tests n'utilisent ni compte ngrok ni réseau : un faux tunnel remplace
ngrok. Les runs créés pendant les tests vont dans un dossier temporaire et ne
se mélangent pas aux vrais.
