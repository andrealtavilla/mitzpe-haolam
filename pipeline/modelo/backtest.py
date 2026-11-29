"""Backtest em janela expandida (walk-forward) de 2020 até hoje.

Para cada ano Y, o modelo é treinado só com dias cujo rótulo já era
conhecido antes de 1º de janeiro de Y (dia + 30 < início de Y) e testado
nos dias de Y. Nada do futuro entra no treino.

Uso:
    python -m pipeline.modelo.backtest --dados dados --saida dados/backtest.json
"""
import argparse
import json
from datetime import date, timedelta

import numpy as np

from ..config import FRENTES
from .dados import NOMES, carregar, ler_json
from .logit import ajustar, logit, prever

FAIXAS = [0, 0.01, 0.05, 0.15, 0.40, 1.0001]
NOMES_FAIXA = ["< 1%", "1 a 5%", "5 a 15%", "15 a 40%", "40% ou mais"]


def brier(p, y):
    return float(np.mean((p - y) ** 2))


def logloss(p, y):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


def tabela_calibracao(p, y):
    linhas = []
    for a, b, nome in zip(FAIXAS[:-1], FAIXAS[1:], NOMES_FAIXA):
        m = (p >= a) & (p < b)
        linhas.append({"faixa": nome, "dias": int(m.sum()),
                       "media_prevista": float(p[m].mean()) if m.any() else None,
                       "frequencia_observada": float(y[m].mean()) if m.any() else None})
    return linhas


def empilhar(tab, filtro):
    X, y30, y7, off, fr, dt = [], [], [], [], [], []
    for f, t in tab.items():
        m = filtro(t)
        X.append(t["X"][m]); y30.append(t["y30"][m]); y7.append(t["y7"][m])
        off.append(logit(t["prior30"][m])); fr += [f] * int(m.sum())
        dt += [d for d, k in zip(t["datas"], m) if k]
    return np.vstack(X), np.concatenate(y30), np.concatenate(y7), np.concatenate(off), np.array(fr), np.array(dt)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dados", default="dados")
    ap.add_argument("--saida", default="dados/backtest.json")
    ap.add_argument("--l2", type=float, default=10.0)
    a = ap.parse_args()

    tab = carregar(ler_json(f"{a.dados}/historico_gdelt.json"), ler_json(f"{a.dados}/historico_mercados.json"),
                   ler_json("pipeline/eventos.json"))
    ultimo = date.fromisoformat(max(next(iter(tab.values()))["datas"]))
    anos = range(2020, ultimo.year + 1)

    oos = {"p": [], "prior": [], "y30": [], "y7": [], "frente": [], "data": []}
    pesos_ano = {}
    for Y in anos:
        corte = (date(Y, 1, 1) - timedelta(days=31)).isoformat()
        tr = lambda t: np.array([d <= corte for d in t["datas"]]) & ~t["ativo"] & t["completo"]
        te = lambda t: np.array([d[:4] == str(Y) for d in t["datas"]]) & ~t["ativo"] & t["completo"]
        Xtr, ytr, _, otr, _, _ = empilhar(tab, tr)
        Xte, yte, y7te, ote, fte, dte = empilhar(tab, te)
        if len(yte) == 0:
            continue
        b, w = ajustar(Xtr, ytr, otr, l2=a.l2)
        pesos_ano[Y] = {"positivos_treino": int(ytr.sum()), "intercepto": float(b), **{n: float(v) for n, v in zip(NOMES, w)}}
        oos["p"] += list(prever(Xte, ote, b, w)); oos["prior"] += list(1 / (1 + np.exp(-ote)))
        oos["y30"] += list(yte); oos["y7"] += list(y7te); oos["frente"] += list(fte); oos["data"] += list(dte)

    p, pr, y30, y7 = (np.array(oos[k]) for k in ("p", "prior", "y30", "y7"))
    fr = np.array(oos["frente"])
    # 7 dias derivado pela taxa λ (mesma regra do site)
    p7 = 1 - (1 - p) ** (7 / 30)
    pr7 = 1 - (1 - pr) ** (7 / 30)
    # Baseline ingênuo extra: frequência média do treino inteiro, constante
    clim = np.full_like(p, y30.mean())

    res = {
        "periodo_teste": [min(oos["data"]), max(oos["data"])],
        "dias_avaliados": int(len(p)),
        "dias_positivos_30d": int(y30.sum()),
        "geral_30d": {
            "modelo": {"brier": brier(p, y30), "logloss": logloss(p, y30)},
            "so_taxa_base": {"brier": brier(pr, y30), "logloss": logloss(pr, y30)},
            "constante_media": {"brier": brier(clim, y30), "logloss": logloss(clim, y30), "nota": "usa a média do período de teste: é um limite otimista"},
        },
        "geral_7d": {
            "modelo": {"brier": brier(p7, y7), "logloss": logloss(p7, y7)},
            "so_taxa_base": {"brier": brier(pr7, y7), "logloss": logloss(pr7, y7)},
        },
        "por_frente_30d": {f: {"dias": int((fr == f).sum()), "positivos": int(y30[fr == f].sum()),
                               "modelo_brier": brier(p[fr == f], y30[fr == f]), "taxa_base_brier": brier(pr[fr == f], y30[fr == f])}
                           for f in FRENTES},
        "calibracao_modelo": tabela_calibracao(p, y30),
        "calibracao_taxa_base": tabela_calibracao(pr, y30),
        "pesos_por_ano": pesos_ano,
    }
    # Como o modelo se comportou antes de cada episódio real
    ev = ler_json("pipeline/eventos.json")
    antes = []
    for f in FRENTES:
        for e in ev.get(f, []):
            ini = date.fromisoformat(e["inicio"])
            jan = [(ini - timedelta(days=k)).isoformat() for k in (30, 14, 7, 1)]
            idx = {d: i for i, (d, ff) in enumerate(zip(oos["data"], oos["frente"])) if ff == f}
            antes.append({"frente": f, "inicio": e["inicio"],
                          **{f"p30_{k}d_antes": (float(p[idx[d]]) if d in idx else None) for k, d in zip((30, 14, 7, 1), jan)},
                          "taxa_base_1d_antes": float(pr[idx[jan[-1]]]) if jan[-1] in idx else None})
    res["antes_dos_episodios"] = antes
    # Série diária fora da amostra (para gráficos)
    res["serie"] = [{"data": d, "frente": f, "p30": round(float(x), 5), "taxa_base": round(float(b), 5), "y30": int(y)}
                    for d, f, x, b, y in zip(oos["data"], oos["frente"], p, pr, y30)]

    # Modelo final: treinado com tudo que tem rótulo
    Xall, yall, _, oall, _, _ = empilhar(tab, lambda t: ~t["ativo"] & t["completo"])
    b, w = ajustar(Xall, yall, oall, l2=a.l2)
    res["modelo_final"] = {"intercepto": float(b), "pesos": {n: float(v) for n, v in zip(NOMES, w)},
                           "l2": a.l2, "positivos": int(yall.sum()), "dias": int(len(yall))}
    with open(a.saida, "w", encoding="utf-8") as fh:
        json.dump(res, fh, ensure_ascii=False, indent=1)
    g = res["geral_30d"]
    print(f"Dias avaliados: {res['dias_avaliados']} ({res['dias_positivos_30d']} com evento em 30 dias)")
    for k, v in g.items():
        print(f"  {k:16s} Brier {v['brier']:.5f}  log loss {v['logloss']:.4f}")
    print("Calibração do modelo:")
    for l in res["calibracao_modelo"]:
        print("  ", l)
    print("Antes dos episódios:")
    for l in antes:
        print("  ", l)


if __name__ == "__main__":
    main()
