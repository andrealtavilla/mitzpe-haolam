"""Backtest em janela expandida (walk-forward) de 2020 até hoje.

Para cada ano Y, o modelo é treinado só com dias cujo rótulo já era
conhecido antes de 1º de janeiro de Y (dia + 30 < início de Y) e testado
nos dias de Y. Nada do futuro entra no treino.

Uso:
    python -m pipeline.modelo.backtest --dados dados --saida dados/backtest.json
"""
import argparse
import json
import os
from datetime import date, timedelta

import numpy as np

from ..config import FRENTES
from .dados import GRUPOS, NOMES, _inicios_ucdp, carregar, ler_json, prior_30d
from .logit import covariancia, ajustar, logit, prever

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


def empilhar(tab, filtro, cols, prior_key="prior30", alvo=30):
    X, y30, y7, off, fr, dt = [], [], [], [], [], []
    for f, t in tab.items():
        m = filtro(t)
        X.append(t["X"][m][:, cols]); y30.append(t["y30"][m]); y7.append(t["y7"][m])
        pr = t[prior_key][m]
        if alvo == 7:
            pr = 1 - (1 - pr) ** (7 / 30)
        off.append(logit(pr)); fr += [f] * int(m.sum())
        dt += [d for d, k in zip(t["datas"], m) if k]
    return np.vstack(X), np.concatenate(y30), np.concatenate(y7), np.concatenate(off), np.array(fr), np.array(dt)


def walk_forward(tab, cols, l2, prior_key, anos, alvo=30):
    """Previsões fora da amostra, ano a ano. Devolve dict de arrays e pesos por ano."""
    oos = {"p": [], "prior": [], "y30": [], "y7": [], "frente": [], "data": []}
    pesos = {}
    for Y in anos:
        corte = (date(Y, 1, 1) - timedelta(days=31)).isoformat()
        tr = lambda t: np.array([d <= corte for d in t["datas"]]) & ~t["ativo"] & t["completo"]
        te = lambda t: np.array([d[:4] == str(Y) for d in t["datas"]]) & ~t["ativo"] & t["completo"]
        Xtr, ytr30, ytr7, otr, _, _ = empilhar(tab, tr, cols, prior_key, alvo)
        ytr = ytr7 if alvo == 7 else ytr30
        Xte, yte, y7te, ote, fte, dte = empilhar(tab, te, cols, prior_key, alvo)
        if len(yte) == 0:
            continue
        if cols:
            b, w = ajustar(Xtr, ytr, otr, l2=l2)
            p = prever(Xte, ote, b, w)
        else:
            b, w = 0.0, np.zeros(0)
            p = 1 / (1 + np.exp(-ote))
        if alvo == 7:   # volta para 30 dias pela taxa constante
            p = 1 - (1 - p) ** (30 / 7)
            ote = logit(1 - (1 - 1 / (1 + np.exp(-ote))) ** (30 / 7))
        pesos[Y] = {"positivos_treino": int(ytr.sum()), "intercepto": float(b), **{NOMES[c]: float(v) for c, v in zip(cols, w)}}
        oos["p"] += list(p); oos["prior"] += list(1 / (1 + np.exp(-ote)))
        oos["y30"] += list(yte); oos["y7"] += list(y7te); oos["frente"] += list(fte); oos["data"] += list(dte)
    return {k: np.array(v) for k, v in oos.items()}, pesos


def metricas(o):
    p, y30, y7 = o["p"], o["y30"], o["y7"]
    p7 = 1 - (1 - p) ** (7 / 30)
    return {"brier_30d": brier(p, y30), "logloss_30d": logloss(p, y30),
            "brier_7d": brier(p7, y7), "logloss_7d": logloss(p7, y7)}


def calcular_priors(tab, eventos, ucdp_anos, configs):
    """Acrescenta uma coluna de prior por configuração."""
    for nome, (usar_ucdp, meia_vida, alfa) in configs.items():
        for f, t in tab.items():
            ev = [date.fromisoformat(e["inicio"]) for e in eventos.get(f, [])]
            dd = [date.fromisoformat(d) for d in t["datas"]]
            antigos = _inicios_ucdp((ucdp_anos or {}).get(f), dd[0]) if usar_ucdp else None
            t["prior_" + nome] = np.array([prior_30d(d, [a for a in ev if a <= d], antigos, dd[0], meia_vida, alfa) for d in dd])


PRIORS = {
    "jeffreys_5anos": (False, None, 0.5),
    "ucdp_desde_1946": (True, None, 0.5),
    "ucdp_meia_vida_10anos": (True, 10, 0.25),
    "ucdp_meia_vida_5anos": (True, 5, 0.1),
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dados", default="dados")
    ap.add_argument("--saida", default="dados/backtest.json")
    a = ap.parse_args()
    ler = lambda n: ler_json(f"{a.dados}/{n}") if os.path.exists(f"{a.dados}/{n}") else None
    eventos = ler_json("pipeline/eventos.json")
    ucdp_anos = ler("historico_ucdp.json")
    tab = carregar(ler("historico_gdelt.json"), ler("historico_mercados.json") or {}, eventos, ler("historico_fcdo.json"))
    priors = PRIORS if ucdp_anos else {k: v for k, v in PRIORS.items() if not v[0]}
    calcular_priors(tab, eventos, ucdp_anos, priors)
    ultimo = date.fromisoformat(max(next(iter(tab.values()))["datas"]))
    anos = range(2020, ultimo.year + 1)

    idx = {g: [NOMES.index(n) for n in ns] for g, ns in GRUPOS.items()}
    conjuntos = {
        "so_taxa_base": [],
        "noticias": idx["noticias"],
        "noticias+mercados": idx["noticias"] + idx["mercados"],
        "noticias+mercados+avisos": idx["noticias"] + idx["mercados"] + idx["avisos_reino_unido"],
        "noticias+avisos": idx["noticias"] + idx["avisos_reino_unido"],
    }
    tabela, guardado = [], {}
    for pn in priors:
        for cn, cols in conjuntos.items():
            for alvo in (30, 7):
             for l2 in ([None] if not cols else [30.0, 100.0, 300.0, 1000.0]):
                if not cols and alvo == 7:
                    continue
                o, pesos = walk_forward(tab, cols, l2 or 0, "prior_" + pn, anos, alvo)
                m = metricas(o)
                chave = f"{pn} | {cn}" + (f" | l2={l2:g} | alvo {alvo}d" if l2 else "")
                tabela.append({"config": chave, "prior": pn, "sinais": cn, "l2": l2, "alvo": alvo, **m})
                guardado[chave] = (o, pesos, pn, cols, l2, alvo)
                print(f"{chave:58s} Brier30 {m['brier_30d']:.5f}  LL30 {m['logloss_30d']:.4f}  LL7 {m['logloss_7d']:.4f}", flush=True)
    tabela.sort(key=lambda r: r["logloss_30d"])
    melhor = tabela[0]["config"]
    melhor_base = min((r for r in tabela if r["sinais"] == "so_taxa_base"), key=lambda r: r["logloss_30d"])["config"]
    o, pesos, pn, cols, l2, alvo = guardado[melhor]
    ob = guardado[melhor_base][0]
    fr = o["frente"]

    res = {
        "aviso": "A escolha da melhor configuração foi feita olhando o próprio período de teste, o que deixa os números um pouco otimistas.",
        "periodo_teste": [str(min(o["data"])), str(max(o["data"]))],
        "dias_avaliados": int(len(o["p"])),
        "dias_positivos_30d": int(o["y30"].sum()),
        "ranking": tabela,
        "melhor": melhor,
        "melhor_so_taxa_base": melhor_base,
        "por_frente_30d": {f: {"dias": int((fr == f).sum()), "positivos": int(o["y30"][fr == f].sum()),
                               "modelo_brier": brier(o["p"][fr == f], o["y30"][fr == f]),
                               "taxa_base_brier": brier(ob["p"][ob["frente"] == f], ob["y30"][ob["frente"] == f])}
                           for f in FRENTES},
        "calibracao_modelo": tabela_calibracao(o["p"], o["y30"]),
        "calibracao_taxa_base": tabela_calibracao(ob["p"], ob["y30"]),
        "pesos_por_ano": pesos,
    }
    antes = []
    for f in FRENTES:
        for e in eventos.get(f, []):
            ini = date.fromisoformat(e["inicio"])
            jan = [(ini - timedelta(days=k)).isoformat() for k in (30, 14, 7, 1)]
            pos = {d: i for i, (d, ff) in enumerate(zip(o["data"], o["frente"])) if ff == f}
            posb = {d: i for i, (d, ff) in enumerate(zip(ob["data"], ob["frente"])) if ff == f}
            antes.append({"frente": f, "inicio": e["inicio"],
                          **{f"modelo_{k}d_antes": (float(o["p"][pos[d]]) if d in pos else None) for k, d in zip((30, 14, 7, 1), jan)},
                          **{f"taxa_base_{k}d_antes": (float(ob["p"][posb[d]]) if d in posb else None) for k, d in zip((30, 7, 1), [jan[0], jan[2], jan[3]])}})
    res["antes_dos_episodios"] = antes
    res["serie"] = [{"data": str(d), "frente": str(f), "p30": round(float(x), 5), "taxa_base": round(float(b), 5), "y30": int(y)}
                    for d, f, x, b, y in zip(o["data"], o["frente"], o["p"], ob["p"], o["y30"])]

    # Modelo final com a melhor configuração, treinado com tudo que tem rótulo
    if cols:
        Xall, y30a, y7a, oall, _, _ = empilhar(tab, lambda t: ~t["ativo"] & t["completo"], cols, "prior_" + pn, alvo)
        yall = y7a if alvo == 7 else y30a
        b, w = ajustar(Xall, yall, oall, l2=l2)
        res["modelo_final"] = {"prior": pn, "alvo_dias": alvo, "prior_config": list(priors[pn]), "intercepto": float(b),
                               "pesos": {NOMES[c]: float(v) for c, v in zip(cols, w)}, "l2": l2, "positivos": int(yall.sum()),
                               "covariancia": covariancia(Xall, oall, b, w, l2).round(8).tolist()}
    else:
        res["modelo_final"] = {"prior": pn, "prior_config": list(priors[pn]), "intercepto": 0.0, "pesos": {}, "l2": None}
    with open(a.saida, "w", encoding="utf-8") as fh:
        json.dump(res, fh, ensure_ascii=False, indent=1)
    print("\nMelhor:", melhor, "| melhor só taxa-base:", melhor_base)
    for l in res["calibracao_modelo"]:
        print("  ", l)
    for l in antes:
        print("  ", l)


if __name__ == "__main__":
    main()
