"""Fase de melhoria: testa variações do modelo fora da amostra (ano a ano).

Variações:
  - base: modelo atual (prior UCDP meia-vida 5 anos + 8 sinais de notícias)
  - l2 menor: penalização mais fraca (modelo menos "encolhido")
  - excitação (Hawkes simplificado): depois de um confronto, o risco fica
    elevado por um tempo e decai exponencialmente
  - recalibração de Platt: corrige a curva de calibração com os anos anteriores

Só entra no site o que melhorar fora da amostra.
Uso: python -m pipeline.modelo.melhorias --dados <dir> --saida <arquivo>
"""
import argparse
import json
import math
import os
from datetime import date, timedelta

import numpy as np

from .backtest import FAIXAS, NOMES_FAIXA, brier, calcular_priors, empilhar, logloss
from .dados import GRUPOS, NOMES, carregar, ler_json
from .logit import ajustar, logit, prever, sig

PRIOR = "prior_ucdp_meia_vida_5anos"
TAUS = (30, 90)


def adicionar_excitacao(tab, eventos):
    """Soma de exp(-(d - fim)/τ) dos confrontos já terminados antes do dia d."""
    for f, t in tab.items():
        fins = [date.fromisoformat(e["fim"]) for e in eventos.get(f, [])]
        dd = [date.fromisoformat(d) for d in t["datas"]]
        ex = np.zeros((len(dd), len(TAUS)))
        for i, d in enumerate(dd):
            for k, tau in enumerate(TAUS):
                ex[i, k] = sum(math.exp(-(d - x).days / tau) for x in fins if x < d)
        t["X"] = np.hstack([t["X"], ex])


def wilson(k, n, z=1.96):
    if n == 0:
        return (None, None)
    p = k / n
    c = (p + z * z / (2 * n)) / (1 + z * z / n)
    m = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return (max(0.0, c - m), min(1.0, c + m))


def episodios_na_faixa(p, y, datas, a, b):
    """Quantos inícios de confronto distintos aparecem como positivos na faixa (casos independentes)."""
    m = (p >= a) & (p < b) & (y == 1)
    return len({d[:7] for d in datas[m]})   # aproximação: um por mês


def calibracao(p, y, datas):
    out = []
    for a, b, nome in zip(FAIXAS[:-1], FAIXAS[1:], NOMES_FAIXA):
        m = (p >= a) & (p < b)
        n, k = int(m.sum()), int(y[m].sum())
        out.append({"faixa": nome, "dias": n, "prevista": float(p[m].mean()) if n else None,
                    "observada": k / n if n else None, "ic95_ingenuo": wilson(k, n),
                    "episodios_independentes": episodios_na_faixa(p, y, datas, a, b)})
    return out


def walk(tab, cols, l2, anos, platt=False):
    p_all, y_all, d_all, f_all, lp_all = [], [], [], [], []
    hist_lp, hist_y = [], []      # previsões fora da amostra dos anos anteriores (para Platt)
    for Y in anos:
        corte = (date(Y, 1, 1) - timedelta(days=31)).isoformat()
        tr = lambda t: np.array([d <= corte for d in t["datas"]]) & ~t["ativo"] & t["completo"]
        te = lambda t: np.array([d[:4] == str(Y) for d in t["datas"]]) & ~t["ativo"] & t["completo"]
        Xtr, ytr, _, otr, _, _ = empilhar(tab, tr, cols, PRIOR, 30)
        Xte, yte, _, ote, fte, dte = empilhar(tab, te, cols, PRIOR, 30)
        if not len(yte):
            continue
        b, w = ajustar(Xtr, ytr, otr, l2=l2)
        lp = ote + b + np.nan_to_num(Xte) @ w
        p = sig(lp)
        if platt and hist_y and sum(hist_y) > 0:
            # recalibração: logit(p') = a + c·logit(p), ajustada só com anos anteriores, com encolhimento para a=0, c=1
            A = np.array(hist_lp)[:, None]
            a0, c0 = ajustar(A, np.array(hist_y), np.array(hist_lp), l2=5.0)   # offset = lp → estima correções
            p = sig(lp + a0 + c0[0] * lp)
        hist_lp += list(lp); hist_y += list(yte)
        p_all += list(p); y_all += list(yte); d_all += list(dte); f_all += list(fte); lp_all += list(lp)
    return np.array(p_all), np.array(y_all), np.array(d_all), np.array(f_all)


def antes(p, d, f, eventos):
    out = []
    pos = {(ff, dd): i for i, (ff, dd) in enumerate(zip(f, d))}
    for fr, evs in eventos.items():
        if fr.startswith("_"):
            continue
        for e in evs:
            ini = date.fromisoformat(e["inicio"])
            linha = {"frente": fr, "inicio": e["inicio"]}
            for k in (30, 14, 7, 1):
                i = pos.get((fr, (ini - timedelta(days=k)).isoformat()))
                linha[f"{k}d"] = round(float(p[i]), 4) if i is not None else None
            out.append(linha)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dados", default="dados")
    ap.add_argument("--saida", default="dados/melhorias.json")
    a = ap.parse_args()
    ler = lambda n: ler_json(f"{a.dados}/{n}") if os.path.exists(f"{a.dados}/{n}") else None
    eventos = ler_json("pipeline/eventos.json")
    tab = carregar(ler("historico_gdelt.json"), {}, eventos, None)
    calcular_priors(tab, eventos, ler("historico_ucdp.json"), {"ucdp_meia_vida_5anos": (True, 5, 0.1)})
    adicionar_excitacao(tab, eventos)
    nomes = NOMES + [f"excitacao_{t}d" for t in TAUS]
    noticias = [NOMES.index(n) for n in GRUPOS["noticias"]]
    exc = [len(NOMES) + k for k in range(len(TAUS))]
    anos = range(2020, 2027)

    variantes = {}
    for l2 in (3.0, 10.0, 30.0):
        variantes[f"noticias | l2={l2:g}"] = (noticias, l2, False)
        variantes[f"noticias+excitacao | l2={l2:g}"] = (noticias + exc, l2, False)
        variantes[f"noticias+excitacao | l2={l2:g} | platt"] = (noticias + exc, l2, True)
    variantes["noticias | l2=30 | platt"] = (noticias, 30.0, True)

    res = {}
    for nome, (cols, l2, platt) in variantes.items():
        p, y, d, f = walk(tab, cols, l2, anos, platt)
        ira = f == "ira-israel"
        res[nome] = {"logloss30": logloss(p, y), "brier30": brier(p, y),
                     "logloss30_ira": logloss(p[ira], y[ira]),
                     "calibracao": calibracao(p, y, d), "antes": antes(p, d, f, eventos)}
        print(f"{nome:45s} LL {res[nome]['logloss30']:.4f}  Brier {res[nome]['brier30']:.5f}  "
              + "  ".join(f"{c['faixa']}: {c['prevista'] and round(c['prevista']*100,1)}→{c['observada'] and round(c['observada']*100,1)} ({c['dias']})" for c in res[nome]["calibracao"]), flush=True)
    with open(a.saida, "w", encoding="utf-8") as fh:
        json.dump(res, fh, ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
