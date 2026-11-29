"""Séries diárias de mercado: Brent, ouro, ETF de defesa e moedas.

Fonte principal: API de gráficos do Yahoo Finance (gratuita, não oficial).
Alternativa: CSV do Stooq. Se as duas falharem, a série fica de fora e o
pipeline continua.
"""
import csv
import io
from datetime import datetime, timezone

from ..config import MERCADOS
from ..util import baixar

URL_YAHOO = "https://query1.finance.yahoo.com/v8/finance/chart/{t}?range=6mo&interval=1d"
URL_STOOQ = "https://stooq.com/q/d/l/?s={t}&i=d"


def _yahoo(ticker):
    j = baixar(URL_YAHOO.format(t=ticker), timeout=30).json()
    res = j["chart"]["result"][0]
    fech = res["indicators"]["quote"][0]["close"]
    serie = {}
    for ts, v in zip(res["timestamp"], fech):
        if v is not None:
            serie[datetime.fromtimestamp(ts, timezone.utc).date().isoformat()] = round(float(v), 4)
    if not serie:
        raise ValueError("série vazia")
    return serie


def _stooq(ticker):
    texto = baixar(URL_STOOQ.format(t=ticker), timeout=30).text
    linhas = list(csv.DictReader(io.StringIO(texto)))
    serie = {l["Date"]: float(l["Close"]) for l in linhas if l.get("Close") not in (None, "", "null")}
    if not serie:
        raise ValueError("série vazia ou formato inesperado")
    return dict(sorted(serie.items())[-130:])


def coletar(registro):
    """Devolve {chave: {data: fechamento}} e registra o status de cada série."""
    saida = {}
    for chave, cfg in MERCADOS.items():
        erros = []
        for nome, fn, t in (("Yahoo", _yahoo, cfg["yahoo"]), ("Stooq", _stooq, cfg["stooq"])):
            try:
                saida[chave] = fn(t)
                registro.ok(f"mercado:{chave}", f"{nome} {t}, {len(saida[chave])} dias")
                break
            except Exception as e:
                erros.append(f"{nome}: {e}")
        else:
            registro.falha(f"mercado:{chave}", "; ".join(erros))
    return saida
