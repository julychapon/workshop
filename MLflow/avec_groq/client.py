"""Accès à l'API Groq, derrière une interface simple que les tests peuvent simuler."""

import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Protocol

RACINE = Path(__file__).resolve().parent.parent


@dataclass(frozen=True)
class Reponse:
    texte: str
    tokens_entree: int
    tokens_sortie: int


class ClientChat(Protocol):
    def completer(self, modele: str, messages: list[dict], temperature: float) -> Reponse: ...


class ClientGroq:
    """Appelle Groq et réessaie en cas de dépassement de quota (offre gratuite limitée en requêtes par minute)."""

    def __init__(self, cle: str, tentatives: int = 5, attente_s: float = 10.0,
                 dormir: Callable[[float], None] = time.sleep):
        from groq import Groq

        self._client = Groq(api_key=cle)
        self._tentatives = tentatives
        self._attente_s = attente_s
        self._dormir = dormir

    def completer(self, modele: str, messages: list[dict], temperature: float) -> Reponse:
        from groq import RateLimitError

        for tentative in range(1, self._tentatives + 1):
            try:
                r = self._client.chat.completions.create(
                    model=modele, messages=messages, temperature=temperature
                )
            except RateLimitError:
                if tentative == self._tentatives:
                    raise
                self._dormir(self._attente_s * tentative)
                continue
            return Reponse(
                texte=r.choices[0].message.content or "",
                tokens_entree=r.usage.prompt_tokens,
                tokens_sortie=r.usage.completion_tokens,
            )
        raise AssertionError("inatteignable")


def charger_env(chemin: Path) -> None:
    """Charge les variables du fichier .env dans os.environ, sans écraser celles déjà définies."""
    if not chemin.exists():
        return
    for ligne in chemin.read_text(encoding="utf-8").splitlines():
        ligne = ligne.strip()
        if ligne and not ligne.startswith("#") and "=" in ligne:
            cle, valeur = ligne.split("=", 1)
            os.environ.setdefault(cle.strip(), valeur.strip().strip('"').strip("'"))


def client_depuis_env() -> ClientGroq:
    charger_env(RACINE / ".env")
    cle = os.environ.get("GROQ_API_KEY")
    if not cle:
        raise RuntimeError("GROQ_API_KEY manquante : la mettre dans MLflow/.env (voir .env.example)")
    return ClientGroq(cle)
