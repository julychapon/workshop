"""Version « avec ngrok » : rendre l'interface MLflow accessible par une adresse publique.

Dans la vidéo, MLflow tourne dans Google Colab : son port 5000 est sur une
machine de Google, inaccessible depuis notre navigateur. ngrok ouvre un tunnel
entre ce port et une adresse publique https://….ngrok-free.app.

    1. dans un terminal : mlflow ui --backend-store-uri sqlite:///mlflow.db \\
                              --allowed-hosts "localhost:*,127.0.0.1:*,*.ngrok-free.dev,*.ngrok-free.app" \\
                              --cors-allowed-origins "https://*.ngrok-free.dev,https://*.ngrok-free.app"
    2. dans un autre    : python -m avec_ngrok.tunnel

Sans --allowed-hosts, MLflow refuse les requêtes venues de l'adresse ngrok
(« Invalid Host header - possible DNS rebinding attack detected »).
Sans --cors-allowed-origins, l'interface s'affiche mais la liste des runs
échoue (« Request error INTERNAL_ERROR »).
    3. Ctrl+C pour fermer le tunnel

ATTENTION : l'adresse donne accès à l'interface MLflow à toute personne qui
la connaît, sans mot de passe. Fermer le tunnel dès qu'on a fini.
"""

import argparse
import os
import socket
import time
from typing import Callable, Protocol

from commun.env import charger_env


class ServiceTunnel(Protocol):
    def ouvrir(self, port: int) -> str: ...
    def fermer(self) -> None: ...


class TunnelPyngrok:
    """Tunnel ngrok via pyngrok, comme dans la vidéo. Au premier lancement, pyngrok télécharge le programme ngrok."""

    def __init__(self, authtoken: str):
        from pyngrok import ngrok

        self._ngrok = ngrok
        self._ngrok.set_auth_token(authtoken)

    def ouvrir(self, port: int) -> str:
        self._ngrok.kill()  # ferme un éventuel tunnel resté ouvert
        return self._ngrok.connect(addr=str(port), proto="http").public_url

    def fermer(self) -> None:
        self._ngrok.kill()


def port_ouvert(port: int, hote: str = "127.0.0.1") -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.settimeout(1)
        return s.connect_ex((hote, port)) == 0


def lire_authtoken() -> str:
    charger_env()
    token = os.environ.get("NGROK_AUTHTOKEN")
    if not token:
        raise SystemExit(
            "NGROK_AUTHTOKEN manquant : le copier depuis https://dashboard.ngrok.com/get-started/your-authtoken "
            "dans MLflow/.env (voir .env.example)"
        )
    return token


def attendre_ctrl_c() -> None:
    while True:
        time.sleep(1)


def main(argv=None, service: ServiceTunnel | None = None,
         attendre: Callable[[], None] = attendre_ctrl_c) -> str:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--port", type=int, default=5000, help="port de l'interface MLflow")
    args = parser.parse_args(argv)

    if not port_ouvert(args.port):
        raise SystemExit(
            f"rien n'écoute sur le port {args.port} : lancer d'abord, dans un autre terminal, "
            "mlflow ui --backend-store-uri sqlite:///mlflow.db "
            '--allowed-hosts "localhost:*,127.0.0.1:*,*.ngrok-free.dev,*.ngrok-free.app" '
            '--cors-allowed-origins "https://*.ngrok-free.dev,https://*.ngrok-free.app"'
        )
    service = service or TunnelPyngrok(lire_authtoken())
    url = service.ouvrir(args.port)
    print(f"Interface MLflow accessible sur : {url}")
    print("Cette adresse est publique et sans mot de passe. Ctrl+C pour fermer le tunnel.")
    try:
        attendre()
    except KeyboardInterrupt:
        pass
    finally:
        service.fermer()
        print("Tunnel fermé.")
    return url


if __name__ == "__main__":
    main()
