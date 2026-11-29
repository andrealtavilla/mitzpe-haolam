"""Ferramentas comuns: HTTP com novas tentativas e registro de fontes."""
import time

import requests

from .config import USER_AGENT


def baixar(url, tentativas=3, timeout=60, **kw):
    """GET com novas tentativas e espera crescente. Levanta a última exceção."""
    headers = {"User-Agent": USER_AGENT, **kw.pop("headers", {})}
    erro = None
    for i in range(tentativas):
        try:
            r = requests.get(url, headers=headers, timeout=timeout, **kw)
            if r.status_code == 404:
                r.raise_for_status()  # não adianta tentar de novo
            if r.status_code in (429, 500, 502, 503, 504):
                raise requests.HTTPError(f"HTTP {r.status_code}", response=r)
            r.raise_for_status()
            return r
        except requests.HTTPError as e:
            erro = e
            if e.response is not None and e.response.status_code == 404:
                break
        except requests.RequestException as e:
            erro = e
        time.sleep(2 * (i + 1))
    raise erro


class Registro:
    """Guarda quais fontes funcionaram, para gravar no JSON de saída."""

    def __init__(self):
        self.fontes = {}

    def ok(self, nome, detalhe=""):
        self.fontes[nome] = {"ativa": True, "detalhe": detalhe}

    def falha(self, nome, motivo):
        self.fontes[nome] = {"ativa": False, "detalhe": str(motivo)[:300]}
