"""Monta a tabela diária de features e rótulos para cada frente.

Regra de ouro contra vazamento: a feature do dia d usa só dados até d,
e o rótulo olha só para frente (d+1 até d+30).
"""
import json
from datetime import date, timedelta

import numpy as np

from ..config import FRENTES

CONTAGENS = ["ameacas_13", "postura_15", "forca_18_20", "eventos", "artigos"]
MEDIAS = ["tom_medio", "goldstein_medio"]
MOEDA = {"ira-israel": "usd_ils", "russia-otan": "usd_rub", "china-taiwan": "usd_twd"}

# Nomes das features, na ordem das colunas
NOMES = (
    ["forca_z1", "forca_z7", "ameacas_z7", "postura_z7", "eventos_z7", "artigos_z7", "tom_z7", "goldstein_z7"]
    + ["brent_z5", "ouro_z5", "ita_z5", "moeda_z5"]
)

BASE = 90
PSEUDO_DIAS = 5 * 365   # "história" anterior a 2018 sem eventos, para o prior não começar do zero


def _z(serie, i, janela_recente, base=BASE):
    """z-score da média dos últimos `janela_recente` dias contra os `base` dias anteriores."""
    if i - janela_recente - base + 1 < 0:
        return np.nan
    rec = serie[i - janela_recente + 1: i + 1]
    ant = serie[i - janela_recente - base + 1: i - janela_recente + 1]
    rec, ant = rec[~np.isnan(rec)], ant[~np.isnan(ant)]
    if len(rec) == 0 or len(ant) < 30:
        return np.nan
    sd = ant.std()
    if sd == 0:
        return 0.0
    # dividir por sqrt(n) deixa z1 e z7 na mesma escala
    return float((rec.mean() - ant.mean()) / (sd / np.sqrt(len(rec))))


def _serie_mercado(serie, datas):
    """Fechamento diário com preenchimento para fins de semana, em log."""
    v, out = np.nan, []
    for d in datas:
        if d in serie:
            v = np.log(serie[d])
        out.append(v)
    return np.array(out)


def _ret_z(logp, i, n=5, base=BASE):
    """z-score do retorno de n dias contra a variação típica de n dias no período anterior."""
    if i - n - base < 0 or np.isnan(logp[i]) or np.isnan(logp[i - n]):
        return np.nan
    r = logp[i] - logp[i - n]
    arr = logp[i - base - n: i]          # termina no dia anterior a i
    hist = arr[n:] - arr[:-n]            # retornos de n dias no período base
    hist = hist[~np.isnan(hist)]
    if len(hist) < 30 or hist.std() == 0:
        return np.nan
    return float((r - hist.mean()) / hist.std())


def carregar(hist_gdelt, hist_merc, eventos):
    """Devolve dict por frente com datas, X (n x k), y30, ativo (em guerra), prior30."""
    datas = sorted(hist_gdelt)
    n = len(datas)
    merc = {k: _serie_mercado(v, datas) for k, v in hist_merc.items()}
    vazio = np.full(n, np.nan)
    saida = {}
    for f in FRENTES:
        total = np.array([hist_gdelt[d].get("_total_eventos") or np.nan for d in datas], float)
        taxa = {}
        for m in CONTAGENS:
            v = np.array([(hist_gdelt[d].get(f) or {}).get(m, np.nan) for d in datas], float)
            taxa[m] = v / total * 1e4
        for m in MEDIAS:
            taxa[m] = np.array([np.nan if (hist_gdelt[d].get(f) or {}).get(m) is None else hist_gdelt[d][f][m] for d in datas], float)
        X = np.full((n, len(NOMES)), np.nan)
        for i in range(n):
            X[i] = [
                _z(taxa["forca_18_20"], i, 1), _z(taxa["forca_18_20"], i, 7), _z(taxa["ameacas_13"], i, 7),
                _z(taxa["postura_15"], i, 7), _z(taxa["eventos"], i, 7), _z(taxa["artigos"], i, 7),
                _z(taxa["tom_medio"], i, 7), _z(taxa["goldstein_medio"], i, 7),
                _ret_z(merc.get("brent", vazio), i), _ret_z(merc.get("ouro", vazio), i),
                _ret_z(merc.get("ita", vazio), i), _ret_z(merc.get(MOEDA[f], vazio), i),
            ]
        X = np.clip(X, -6, 6)

        ev = [(date.fromisoformat(e["inicio"]), date.fromisoformat(e["fim"])) for e in eventos.get(f, [])]
        dd = [date.fromisoformat(d) for d in datas]
        y30 = np.zeros(n)
        y7 = np.zeros(n)
        ativo = np.zeros(n, bool)
        prior30 = np.zeros(n)
        for i, d in enumerate(dd):
            ativo[i] = any(a <= d <= b for a, b in ev)
            y30[i] = any(d < a <= d + timedelta(days=30) for a, _ in ev)
            y7[i] = any(d < a <= d + timedelta(days=7) for a, _ in ev)
            # Prior de Jeffreys com o que se sabia ATÉ o dia d
            k = sum(1 for a, _ in ev if a <= d)
            lam = (k + 0.5) / (PSEUDO_DIAS + i + 1)
            prior30[i] = 1 - np.exp(-30 * lam)
        # Dias sem 30 dias de futuro observado não têm rótulo
        completo = np.array([d + timedelta(days=30) <= dd[-1] for d in dd])
        saida[f] = {"datas": datas, "X": X, "y30": y30, "y7": y7, "ativo": ativo, "prior30": prior30, "completo": completo}
    return saida


def ler_json(c):
    with open(c, encoding="utf-8") as fh:
        return json.load(fh)
