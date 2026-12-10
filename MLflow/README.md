# Workshop MLflow : avec et sans Groq

Reproduction du tutoriel vidéo *Comment créer et gérer efficacement des
modèles de Machine Learning avec MLflow*
([vidéo](https://www.youtube.com/watch?v=VuS2kaqMrf4),
[code d'origine](https://github.com/JosueAfouda/MLflow)), en deux versions :

- **sans Groq** : des modèles scikit-learn classiques, comme dans la vidéo ;
- **avec Groq** : le même parcours, mais le « modèle » est un LLM appelé via
  l'API Groq.

Dans les deux cas, on parcourt les étapes de la vidéo : définir une expérience,
y ajouter des runs, les comparer dans l'interface MLflow, puis recharger un
modèle enregistré pour faire des prédictions.

## Jeu de données

[`load_breast_cancer`](https://scikit-learn.org/1.5/modules/generated/sklearn.datasets.load_breast_cancer.html)
de scikit-learn : 569 tumeurs, 30 mesures chacune, classe maligne ou bénigne.
Le jeu est fourni avec scikit-learn, il n'y a rien à télécharger.

- La classe positive (1) est la tumeur **maligne**. scikit-learn code
  l'inverse ; on le retourne dans `commun/donnees.py`.
- Le découpage est le même que dans la vidéo : 60 % pour l'entraînement, 20 %
  pour la validation et 20 % pour le test. Il est identique dans les deux
  versions, pour que les résultats soient comparables.
- Les métriques sont `accuracy`, `precision`, `recall` et `f1`. Le **recall**
  est la plus importante : c'est la part des tumeurs malignes détectées.

## Organisation

```
MLflow/
├── commun/        # données, métriques, rangement des runs, enregistrement des modèles (partagés)
├── sans_groq/
│   ├── premier_modele.py   # partie 1 : 2 expériences × 2 runs, autolog
│   ├── pipeline.py         # partie 2 : pipelines (imputation, scaler, modèle), métriques train/val
│   └── predire.py          # partie 3 : recharger un modèle et prédire
├── avec_groq/
│   ├── client.py           # appel à l'API Groq (avec réessai si le quota est dépassé)
│   ├── classifieur.py      # le LLM emballé en modèle MLflow (pyfunc)
│   ├── experience.py       # un run par modèle Groq × température
│   └── predire.py          # recharger le modèle LLM et prédire
└── tests/                  # pytest, avec un faux client Groq (aucun appel réseau)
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

Toutes les commandes ci-dessous se lancent **depuis le dossier `MLflow/`**.

## Version 1 : sans Groq

```bash
python -m sans_groq.premier_modele
python -m sans_groq.pipeline
```

Chaque script affiche l'adresse du modèle enregistré, par exemple
`models:/m-…` ou `runs:/…/model`. Pour le recharger et prédire sur le jeu de
test :

```bash
python -m sans_groq.predire --model-uri <adresse affichée>
```

## Version 2 : avec Groq

1. Mettre sa clé dans `MLflow/.env` :

   ```bash
   cp .env.example .env
   ```

   Puis remplir `GROQ_API_KEY=` dans le fichier `.env`, qui n'est jamais
   committé.

2. Lancer l'expérience :

   ```bash
   python -m avec_groq.experience
   ```

   Par défaut, on obtient 2 modèles (`openai/gpt-oss-20b`,
   `openai/gpt-oss-120b`) × 2 températures (0 et 1) = **4 runs**, chacun sur
   40 tumeurs du jeu de test, soit **160 appels Groq**.

   - Pour un essai plus léger :

     ```bash
     python -m avec_groq.experience --modeles openai/gpt-oss-20b --temperatures 0 --n-test 10
     ```

   - Pour tester le LLM sans exemples (zero-shot) :

     ```bash
     python -m avec_groq.experience --n-exemples 0
     ```

   Le LLM reçoit les 30 mesures de la tumeur, précédées de 6 exemples
   étiquetés (few-shot). Il répond « malin » ou « bénin ».

   Chaque run enregistre :

   | Quoi | Contenu |
   |---|---|
   | paramètres | modèle, température, nombre d'exemples, nombre de tumeurs, version du prompt |
   | métriques | accuracy, precision, recall, f1, latence moyenne, tokens d'entrée et de sortie, taux de réponses inexploitables |
   | artefacts | `prompt.txt`, `predictions.json` (vérité, prédiction, réponse brute du LLM), le modèle |
   | traces | chaque appel Groq, avec `mlflow.groq.autolog()` (onglet **Traces**) |

   Une réponse inexploitable compte comme « malin » : par prudence, la
   patiente est envoyée en examen.

3. Recharger un modèle LLM et prédire. Le modèle rechargé appelle Groq, sur 10
   tumeurs par défaut :

   ```bash
   python -m avec_groq.predire --model-uri <adresse affichée>
   ```

## Interface MLflow

```bash
mlflow ui --backend-store-uri sqlite:///mlflow.db
```

Ouvrir <http://127.0.0.1:5000>. Les expériences `Reg_Logistic_Models`,
`Decision_Tree_Models`, `Baseline-Models` et `Groq-LLM-Classification`
apparaissent à gauche. Pour comparer des runs, on coche ceux qui nous
intéressent puis on clique sur **Compare**.

## Tests

```bash
pytest
```

Les tests n'appellent jamais Groq. Un faux client renvoie des réponses
prévues à l'avance. Les runs des tests sont écrits dans un dossier
temporaire et ne se mélangent pas aux vrais.
