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
    + ["avisos_seg_7d", "avisos_total_7d"]
)
GRUPOS = {
    "noticias": [n for n in NOMES if n.endswith(("_z1", "_z7"))],
    "mercados": ["brent_z5", "ouro_z5", "ita_z5", "moeda_z5"],
    "avisos_reino_unido": ["avisos_seg_7d", "avisos_total_7d"],
}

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


def _inicios_ucdp(anos, ate):
    """Inícios de episódios antes de `ate`: primeiro ano de cada sequência de anos ativos (1º de julho)."""
    anos = sorted(a for a in (anos or []) if date(a, 7, 1) < ate)
    return [date(a, 7, 1) for k, a in enumerate(anos) if k == 0 or anos[k - 1] != a - 1]


def prior_30d(d, inicios_recentes, inicios_antigos, inicio_recente, meia_vida_anos, alfa=0.5):
    """Taxa-base de 30 dias com o que se sabia até o dia d.

    Estimativa de Jeffreys: (eventos + 0,5) / tempo de observação.
    - Sem UCDP (inicios_antigos None): usa 5 anos fictícios sem eventos antes de 2018.
    - Com UCDP: usa o histórico real desde 1946.
    - Com meia-vida: eventos e dias antigos pesam menos (o mundo muda).
    """
    if inicios_antigos is None:
        lam = (len(inicios_recentes) + 0.5) / (PSEUDO_DIAS + (d - inicio_recente).days + 1)
        return 1 - np.exp(-30 * lam)
    inicio = date(1946, 1, 1)
    dias = (d - inicio).days + 1
    if meia_vida_anos:
        k = np.log(2) / (meia_vida_anos * 365.25)
        peso = lambda x: np.exp(-k * (d - x).days)
        eventos = sum(peso(x) for x in inicios_antigos + inicios_recentes)
        exposicao = (1 - np.exp(-k * dias)) / k
    else:
        eventos = len(inicios_antigos) + len(inicios_recentes)
        exposicao = dias
    lam = (eventos + alfa) / exposicao
    return 1 - np.exp(-30 * lam)


def carregar(hist_gdelt, hist_merc, eventos, hist_fcdo=None, ucdp_anos=None, meia_vida_anos=None, alfa=0.5):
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
        fc = (hist_fcdo or {}).get(f) or {}
        seg = np.array([fc.get(d, {}).get("seguranca", 0) for d in datas], float)
        tot = np.array([fc.get(d, {}).get("mudancas", 0) for d in datas], float)
        if not fc:
            seg[:] = np.nan; tot[:] = np.nan
        X = np.full((n, len(NOMES)), np.nan)
        for i in range(n):
            X[i] = [
                _z(taxa["forca_18_20"], i, 1), _z(taxa["forca_18_20"], i, 7), _z(taxa["ameacas_13"], i, 7),
                _z(taxa["postura_15"], i, 7), _z(taxa["eventos"], i, 7), _z(taxa["artigos"], i, 7),
                _z(taxa["tom_medio"], i, 7), _z(taxa["goldstein_medio"], i, 7),
                _ret_z(merc.get("brent", vazio), i), _ret_z(merc.get("ouro", vazio), i),
                _ret_z(merc.get("ita", vazio), i), _ret_z(merc.get(MOEDA[f], vazio), i),
                # log(1 + n) amortece semanas com muitas atualizações
                np.log1p(np.nansum(seg[max(0, i - 6): i + 1])) if fc else np.nan,
                np.log1p(np.nansum(tot[max(0, i - 6): i + 1])) if fc else np.nan,
            ]
        X = np.clip(X, -6, 6)

        ev = [(date.fromisoformat(e["inicio"]), date.fromisoformat(e["fim"])) for e in eventos.get(f, [])]
        dd = [date.fromisoformat(d) for d in datas]
        y30 = np.zeros(n)
        y7 = np.zeros(n)
        ativo = np.zeros(n, bool)
        prior30 = np.zeros(n)
        inicios_antigos = _inicios_ucdp((ucdp_anos or {}).get(f), dd[0]) if ucdp_anos is not None else None
        for i, d in enumerate(dd):
            ativo[i] = any(a <= d <= b for a, b in ev)
            y30[i] = any(d < a <= d + timedelta(days=30) for a, _ in ev)
            y7[i] = any(d < a <= d + timedelta(days=7) for a, _ in ev)
            prior30[i] = prior_30d(d, [a for a, _ in ev if a <= d], inicios_antigos, dd[0], meia_vida_anos, alfa)
        # Dias sem 30 dias de futuro observado não têm rótulo
        completo = np.array([d + timedelta(days=30) <= dd[-1] for d in dd])
        saida[f] = {"datas": datas, "X": X, "y30": y30, "y7": y7, "ativo": ativo, "prior30": prior30, "completo": completo}
    return saida


def ler_json(c):
    with open(c, encoding="utf-8") as fh:
        return json.load(fh)
