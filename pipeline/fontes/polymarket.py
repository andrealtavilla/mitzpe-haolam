"""Mercados de previsão do Polymarket (API pública Gamma, sem cadastro).

Nesta fase só listamos candidatos por palavra-chave. Um mercado só entra no
modelo depois de conferido à mão contra a definição de evento do site
(seção 2 da especificação) e registrado em pipeline/mapeamento_mercados.json.
"""
import json

from ..config import BUSCA_MERCADOS
from ..util import baixar

URL_BUSCA = "https://gamma-api.polymarket.com/public-search"
URL_MERCADOS = "https://gamma-api.polymarket.com/markets"


def _preco_sim(m):
    """Probabilidade implícita do 'Yes' (outcomePrices vem como texto JSON)."""
    try:
        nomes = json.loads(m.get("outcomes") or "[]")
        precos = [float(x) for x in json.loads(m.get("outcomePrices") or "[]")]
        if "Yes" in nomes:
            return precos[nomes.index("Yes")]
    except (ValueError, TypeError):
        pass
    return None


def _resumo(m):
    return {
        "id": m.get("id"),
        "pergunta": m.get("question"),
        "slug": m.get("slug"),
        "prob_sim": _preco_sim(m),
        "encerra": m.get("endDate"),
        "volume": m.get("volumeNum") or m.get("volume"),
        "ativo": m.get("active"),
        "fechado": m.get("closed"),
    }


def buscar_candidatos(registro):
    cand = {}
    erros = []
    for frente, termos in BUSCA_MERCADOS.items():
        vistos = {}
        for termo in termos:
            try:
                j = baixar(URL_BUSCA, params={"q": termo, "limit_per_type": 20, "events_status": "active"}, timeout=30).json()
                for ev in j.get("events") or []:
                    for m in ev.get("markets") or []:
                        if m.get("closed"):
                            continue
                        vistos[m.get("id")] = _resumo(m)
            except Exception as e:
                erros.append(f"{termo}: {e}")
        cand[frente] = sorted(vistos.values(), key=lambda x: -(float(x["volume"] or 0)))[:15]
    total = sum(len(v) for v in cand.values())
    if total:
        registro.ok("polymarket", f"{total} mercados candidatos" + (f"; {len(erros)} buscas falharam" if erros else ""))
    else:
        registro.falha("polymarket", "; ".join(erros) or "nenhum mercado encontrado")
    return cand


def precos_mapeados(ids):
    """Probabilidade atual dos mercados já aprovados no mapeamento."""
    saida = {}
    for i in ids:
        m = baixar(f"{URL_MERCADOS}/{i}", timeout=30).json()
        saida[i] = _resumo(m)
    return saida
