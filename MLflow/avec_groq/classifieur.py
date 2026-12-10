"""Un LLM Groq utilisé comme classifieur, emballé en modèle MLflow (pyfunc).

Le LLM reçoit les 30 mesures d'une tumeur et quelques exemples étiquetés
(few-shot), puis répond « malin » ou « bénin ». Comme il s'agit d'un modèle
MLflow, on peut l'enregistrer dans un run puis le recharger pour prédire,
exactement comme un modèle scikit-learn.
"""

import re
import time
from dataclasses import dataclass

import mlflow
import pandas as pd

from avec_groq.client import ClientChat, client_depuis_env

VERSION_PROMPT = "v1"
CONSIGNE = (
    "Tu es un assistant d'aide au diagnostic. On te donne 30 mesures calculées sur "
    "l'image numérisée d'une biopsie de masse mammaire (jeu Wisconsin Breast Cancer). "
    "Indique si la tumeur est maligne ou bénigne. "
    "Réponds par un seul mot : « malin » ou « bénin »."
)
_MOTS = re.compile(r"malin|malign|b[ée]nin|benign", re.IGNORECASE)


@dataclass(frozen=True)
class Prediction:
    classe: int | None  # 1 = malin, 0 = bénin, None = réponse inexploitable
    reponse_brute: str
    tokens_entree: int
    tokens_sortie: int
    latence_s: float


def decrire(mesures: pd.Series) -> str:
    return "\n".join(f"{nom} = {valeur:.4g}" for nom, valeur in mesures.items())


def interpreter(texte: str) -> int | None:
    """Garde le dernier mot-clé de la réponse (un modèle qui raisonne peut citer les deux avant de conclure)."""
    trouves = _MOTS.findall(texte)
    if not trouves:
        return None
    return 1 if trouves[-1].lower().startswith("malin") or trouves[-1].lower().startswith("malign") else 0


class ClassifieurLLM(mlflow.pyfunc.PythonModel):
    def __init__(self, modele: str, temperature: float,
                 exemples: list[tuple[dict, int]], client: ClientChat | None = None):
        self.modele = modele
        self.temperature = temperature
        self.exemples = exemples
        self._client = client

    def __getstate__(self):
        # Le client réseau n'est pas enregistré avec le modèle : il est recréé au chargement.
        etat = self.__dict__.copy()
        etat["_client"] = None
        return etat

    def load_context(self, context):
        if self._client is None:
            self._client = client_depuis_env()

    def messages(self, mesures: pd.Series) -> list[dict]:
        msgs = [{"role": "system", "content": CONSIGNE}]
        for exemple, classe in self.exemples:
            msgs.append({"role": "user", "content": decrire(pd.Series(exemple))})
            msgs.append({"role": "assistant", "content": "malin" if classe == 1 else "bénin"})
        msgs.append({"role": "user", "content": decrire(mesures)})
        return msgs

    def predire_detail(self, x: pd.DataFrame) -> list[Prediction]:
        if self._client is None:
            self._client = client_depuis_env()
        resultats = []
        for _, mesures in x.iterrows():
            debut = time.perf_counter()
            r = self._client.completer(self.modele, self.messages(mesures), self.temperature)
            resultats.append(Prediction(
                classe=interpreter(r.texte),
                reponse_brute=r.texte,
                tokens_entree=r.tokens_entree,
                tokens_sortie=r.tokens_sortie,
                latence_s=time.perf_counter() - debut,
            ))
        return resultats

    def predict(self, context, model_input: pd.DataFrame, params=None) -> list[int]:
        # Réponse inexploitable -> « malin » : par prudence, la patiente est envoyée en examen.
        return [1 if p.classe is None else p.classe for p in self.predire_detail(model_input)]


def choisir_exemples(x: pd.DataFrame, y: pd.Series, n: int, seed: int) -> list[tuple[dict, int]]:
    """n exemples d'entraînement, moitié malins moitié bénins, mélangés."""
    if n == 0:
        return []
    moitie = n // 2
    malins = x[y == 1].sample(n - moitie, random_state=seed)
    benins = x[y == 0].sample(moitie, random_state=seed)
    choix = pd.concat([malins, benins]).sample(frac=1, random_state=seed)
    return [(ligne.to_dict(), int(y.loc[idx])) for idx, ligne in choix.iterrows()]
