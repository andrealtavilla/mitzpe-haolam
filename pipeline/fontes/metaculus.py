"""Perguntas do Metaculus. A API exige token: ele vem só do GitHub Secrets
(variável de ambiente METACULUS_TOKEN), nunca do código."""
import json
import os

from ..config import BUSCA_MERCADOS
from ..util import baixar

URL = "https://www.metaculus.com/api/posts/"


def _prob(q):
    """Probabilidade da comunidade. A estrutura da API mudou ao longo do tempo,
    então tentamos os formatos conhecidos."""
    aggs = q.get("aggregations") or {}
    for nome in ("recency_weighted", "unweighted", "metaculus_prediction"):
        ult = (aggs.get(nome) or {}).get("latest") or {}
        for campo in ("centers", "means", "forecast_values"):
            v = ult.get(campo)
            if v:
                return [v[-1]] if campo == "forecast_values" else v
    return []


AMOSTRA = {}


def buscar_candidatos(registro):
    token = os.environ.get("METACULUS_TOKEN")
    if not token:
        registro.falha("metaculus", "token não configurado (METACULUS_TOKEN)")
        return {}
    cand = {}
    try:
        for frente, termos in BUSCA_MERCADOS.items():
            vistos = {}
            for termo in termos:
                j = baixar(URL, params={"search": termo, "statuses": "open", "limit": 20, "with_cp": "true"},
                           headers={"Authorization": f"Token {token}"}, timeout=30).json()
                for p in j.get("results") or []:
                    q = p.get("question") or {}
                    if not AMOSTRA and q:
                        # guarda a estrutura de uma resposta, para depurar o formato
                        AMOSTRA["chaves_question"] = sorted(q.keys())
                        AMOSTRA["aggregations"] = json.dumps(q.get("aggregations"))[:1500]
                    centros = _prob(q)
                    vistos[p.get("id")] = {
                        "id": p.get("id"),
                        "pergunta": p.get("title"),
                        "prob_sim": centros[0] if centros else None,
                        "encerra": q.get("scheduled_close_time"),
                    }
            lista = list(vistos.values())[:15]
            # A busca não traz a previsão da comunidade; a página de cada pergunta traz.
            for item in lista[:6]:
                try:
                    det = baixar(f"{URL}{item['id']}/", params={"with_cp": "true"},
                                 headers={"Authorization": f"Token {token}"}, timeout=30).json()
                    q = det.get("question") or {}
                    c = _prob(q)
                    item["prob_sim"] = c[0] if c else None
                    if "detalhe" not in AMOSTRA:
                        AMOSTRA["detalhe"] = json.dumps(q.get("aggregations"))[:1200]
                        AMOSTRA["cp_reveal_time"] = q.get("cp_reveal_time")
                except Exception as e:
                    item["erro"] = str(e)[:100]
            cand[frente] = lista
        registro.ok("metaculus", f"{sum(len(v) for v in cand.values())} perguntas candidatas")
    except Exception as e:
        registro.falha("metaculus", e)
    return cand
