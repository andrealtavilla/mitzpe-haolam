"""Perguntas do Metaculus. A API exige token: ele vem só do GitHub Secrets
(variável de ambiente METACULUS_TOKEN), nunca do código."""
import os

from ..config import BUSCA_MERCADOS
from ..util import baixar

URL = "https://www.metaculus.com/api/posts/"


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
                    agg = (q.get("aggregations") or {}).get("recency_weighted") or {}
                    ultimo = agg.get("latest") or {}
                    centros = ultimo.get("centers") or []
                    vistos[p.get("id")] = {
                        "id": p.get("id"),
                        "pergunta": p.get("title"),
                        "prob_sim": centros[0] if centros else None,
                        "encerra": q.get("scheduled_close_time"),
                    }
            cand[frente] = list(vistos.values())[:15]
        registro.ok("metaculus", f"{sum(len(v) for v in cand.values())} perguntas candidatas")
    except Exception as e:
        registro.falha("metaculus", e)
    return cand
