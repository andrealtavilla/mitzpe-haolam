"""Sondagem dos mercados de previsão: regras de resolução e histórico de preços.

Serve para comparar maçã com maçã: ler o que cada mercado considera "sim"
e montar o histórico de preços para testar um ensemble fora da amostra.

Uso: python -m pipeline.sondar_mercados > dados/mercados_sondagem.json
"""
import json
import sys

from .util import baixar

GAMMA = "https://gamma-api.polymarket.com"
CLOB = "https://clob.polymarket.com"

TERMOS = [
    "Israel Iran ceasefire", "Israel strike Iran", "Iran strike Israel", "US strike Iran", "Iran attack",
    "Israel military action Iran", "US military action Iran", "Iran retaliation",
    "NATO Russia military clash", "Russia attack NATO", "Russia military action EU", "Article 5",
    "China Taiwan military clash", "China invade Taiwan", "China blockade Taiwan",
]


def buscar(termo, status):
    j = baixar(f"{GAMMA}/public-search", params={"q": termo, "limit_per_type": 50, "events_status": status,
                                                 "keep_closed_markets": 1}, timeout=40).json()
    out = []
    for ev in j.get("events") or []:
        for m in ev.get("markets") or []:
            out.append(m.get("id"))
    return out


def detalhe(mid):
    m = baixar(f"{GAMMA}/markets/{mid}", timeout=40).json()
    try:
        tokens = json.loads(m.get("clobTokenIds") or "[]")
        nomes = json.loads(m.get("outcomes") or "[]")
        precos = json.loads(m.get("outcomePrices") or "[]")
    except ValueError:
        tokens, nomes, precos = [], [], []
    return {"id": mid, "pergunta": m.get("question"), "regras": (m.get("description") or "")[:3000],
            "inicio": m.get("startDate"), "fim": m.get("endDate"), "fechado": m.get("closed"),
            "volume": float(m.get("volumeNum") or m.get("volume") or 0), "nomes": nomes, "precos": precos,
            "token_sim": tokens[nomes.index("Yes")] if "Yes" in nomes and len(tokens) == len(nomes) else None}


def historico(token):
    j = baixar(f"{CLOB}/prices-history", params={"market": token, "interval": "max", "fidelity": 1440}, timeout=60).json()
    return [[p["t"], p["p"]] for p in j.get("history") or []]


def main():
    ids, erros = set(), []
    for t in TERMOS:
        for st in ("active", "resolved", "closed"):
            try:
                ids.update(x for x in buscar(t, st) if x)
            except Exception as e:
                erros.append(f"busca {t}/{st}: {str(e)[:120]}")
    mercados = []
    for mid in sorted(ids):
        try:
            d = detalhe(mid)
        except Exception as e:
            erros.append(f"mercado {mid}: {str(e)[:120]}")
            continue
        q = (d["pergunta"] or "").lower()
        relevante = any(k in q for k in ("iran", "israel", "russia", "nato", "taiwan", "china"))
        if not relevante:
            continue
        if d["token_sim"] and d["volume"] >= 20000:
            try:
                d["historico"] = historico(d["token_sim"])
            except Exception as e:
                d["historico_erro"] = str(e)[:200]
        mercados.append(d)
    json.dump({"mercados": mercados, "erros": erros[:50]}, sys.stdout, ensure_ascii=False)
    print(f"{len(mercados)} mercados, {sum(1 for m in mercados if m.get('historico'))} com histórico, {len(erros)} erros", file=sys.stderr)


if __name__ == "__main__":
    main()
