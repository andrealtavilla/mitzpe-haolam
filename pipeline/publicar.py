"""Transforma a coleta em previsões e grava os arquivos que o site lê.

Uso:
    python -m pipeline.publicar --dados dados --site site

Grava:
    site/data/latest.json   estado atual das 3 frentes (o site lê este arquivo)
    site/data/history.json  registro de todas as previsões, para conferir acertos

Regra de segurança: se a coleta essencial falhou (notícias das últimas 24h
ou histórico curto demais), NADA é sobrescrito. O site continua mostrando a
última versão válida e, passadas 12 horas, avisa que os dados estão velhos.
Sai com código 2 nesse caso, para o workflow abrir um alerta.
"""
import argparse
import json
import math
import os
import re
import sys
from datetime import date, datetime, timedelta, timezone

import numpy as np

from .config import FRENTES
from .modelo.dados import BASE, NOMES, carregar
from .modelo.horizontes import lambda_de, prob_em
from .modelo.logit import logit, sig

AQUI = os.path.dirname(__file__)
VERSAO = 1
Z80 = 1.2816                       # meia largura do intervalo de 80% em desvios-padrão
HORARIOS_UTC = (0, 6, 12, 18)      # cron do workflow (minuto 23)
MIN_DIAS = 7 + BASE                # dias de histórico para calcular a média de 7 dias contra 90

FAIXAS = [("ESTAVEL", 0.0), ("ATENCAO", 0.01), ("TENSAO", 0.05), ("ALERTA", 0.15), ("MAXIMO", 0.40)]

INFO = {
    "ira-israel": {"nome": "Irã x Israel/EUA", "curto": "Irã e Israel", "partes": "Irã, Israel e EUA"},
    "russia-otan": {"nome": "Rússia x OTAN", "curto": "Rússia e OTAN", "partes": "Rússia e países da OTAN"},
    "china-taiwan": {"nome": "China x Taiwan", "curto": "China e Taiwan", "partes": "China e Taiwan"},
}

# Como cada sinal aparece para o leitor: (grupo no gráfico, descrição na frase, sentido do "acima")
SINAIS = {
    "forca_z1": ("Ataques e uso de força", "Registros de uso de força nas últimas 24 horas", ("acima", "abaixo")),
    "forca_z7": ("Ataques e uso de força", "Registros de uso de força na última semana", ("acima", "abaixo")),
    "ameacas_z7": ("Ameaças", "Ameaças entre as partes na última semana", ("acima", "abaixo")),
    "postura_z7": ("Movimentação militar", "Notícias de tropas, exercícios e alerta militar na última semana", ("acima", "abaixo")),
    "eventos_z7": ("Volume de notícias", "Volume de notícias envolvendo as partes na última semana", ("acima", "abaixo")),
    "artigos_z7": ("Volume de notícias", "Quantidade de reportagens sobre as partes na última semana", ("acima", "abaixo")),
    "tom_z7": ("Tom das notícias", "Tom das notícias sobre as partes na última semana", ("mais ameno", "mais pesado")),
    "goldstein_z7": ("Tom das notícias", "Equilíbrio entre gestos de cooperação e de conflito na última semana", ("mais cooperativo", "mais hostil")),
}
GRUPOS_TXT = {
    "Ataques e uso de força": "notícias de ataques",
    "Ameaças": "notícias de ameaças",
    "Movimentação militar": "tropas e exercícios",
    "Volume de notícias": "atenção da imprensa",
    "Tom das notícias": "imprensa mundial",
}


def _ler(caminho, padrao=None):
    try:
        with open(caminho, encoding="utf-8") as f:
            return json.load(f)
    except (FileNotFoundError, json.JSONDecodeError):
        return padrao


def _gravar(caminho, obj, compacto=False):
    os.makedirs(os.path.dirname(caminho), exist_ok=True)
    tmp = caminho + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        if compacto:
            json.dump(obj, f, ensure_ascii=False, separators=(",", ":"))
        else:
            json.dump(obj, f, ensure_ascii=False, indent=1)
    os.replace(tmp, caminho)


def estado_de(p30):
    e = FAIXAS[0][0]
    for nome, lim in FAIXAS:
        if p30 >= lim:
            e = nome
    return e


def _nivel(z):
    a = abs(z)
    if a < 1:
        return None
    return "muito" if a >= 3 else "bem" if a >= 2 else "um pouco"


def frase_sinal(nome, z, contrib):
    """Frase de modelo, montada só com o valor do sinal. Nada é inventado."""
    _, desc, (alto, baixo) = SINAIS[nome]
    nivel = _nivel(z)
    if nivel is None:
        txt = f"{desc}: dentro do normal dos últimos 90 dias"
    else:
        lado = alto if z > 0 else baixo
        normal = " do normal" if lado in ("acima", "abaixo") else " que o normal"
        txt = f"{desc}: {nivel} {lado}{normal} dos últimos 90 dias"
    direcao = "up" if contrib > 0.02 else "down" if contrib < -0.02 else "flat"
    return [direcao, txt]


def carregar_modelo():
    r = _ler(os.path.join(AQUI, "modelo", "resultado_backtest.json"))
    m = r["modelo_final"]
    cols = [NOMES.index(n) for n in m["pesos"]]
    return {
        "b": m["intercepto"],
        "w": np.array(list(m["pesos"].values())),
        "nomes": list(m["pesos"]),
        "cols": cols,
        "cov": np.array(m["covariancia"]) if m.get("covariancia") else None,
        "prior_config": m["prior_config"],
        "config": r.get("melhor"),
        "resultado": r,
    }


def prever_tabela(hist_gdelt, eventos, ucdp, modelo):
    """Previsão para cada dia da tabela e cada frente."""
    _, meia_vida, alfa = modelo["prior_config"]
    tab = carregar(hist_gdelt, {}, eventos, None, ucdp, meia_vida, alfa)
    saida = {}
    for f, t in tab.items():
        X = np.nan_to_num(t["X"][:, modelo["cols"]], nan=0.0)
        L = logit(t["prior30"]) + modelo["b"] + X @ modelo["w"]
        if modelo["cov"] is not None:
            A = np.hstack([np.ones((len(X), 1)), X])
            se = np.sqrt(np.einsum("ij,jk,ik->i", A, modelo["cov"], A))
        else:
            se = np.zeros(len(X))
        valido = ~np.isnan(t["X"][:, modelo["cols"]]).all(axis=1)
        saida[f] = {"datas": t["datas"], "X": X, "L": L, "se": se, "prior30": t["prior30"],
                    "ativo": t["ativo"], "valido": valido}
    return saida


def _arred(x, n=5):
    return None if x is None or (isinstance(x, float) and math.isnan(x)) else round(float(x), n)


def resumo_dia(pv, i):
    """Os números de uma frente em um dia (posição i da tabela)."""
    L, se = float(pv["L"][i]), float(pv["se"][i])
    p30 = float(sig(L))
    lam = lambda_de(min(p30, 0.999999), 30)
    return {
        "p30": _arred(p30), "p7": _arred(prob_em(lam, 7)), "p1": _arred(prob_em(lam, 1)),
        "lo": _arred(sig(L - Z80 * se)), "hi": _arred(sig(L + Z80 * se)),
        "prior30": _arred(pv["prior30"][i]),
    }


# Mercados de previsão comparáveis por frente: (padrão da pergunta, "sim" = ataque?, descrição em português)
# Todos contam ataque de um lado só; nossa definição exige ataque e resposta em até 7 dias.
TIPOS_MERCADO = {
    "ira-israel": [
        (r"^israel x iran ceasefire continues through", False, "o cessar-fogo entre Israel e Irã acabar"),
        (r"^us x iran ceasefire continues through", False, "o cessar-fogo entre EUA e Irã acabar"),
        (r"^(us strikes iran|will us or israel strike iran|israel strikes iran) by", True, "Israel ou EUA atacarem o Irã"),
        (r"^iran strike on israel by", True, "o Irã atacar Israel"),
    ],
    "russia-otan": [(r"^nato x russia military clash by", True, "um choque militar entre OTAN e Rússia")],
    "china-taiwan": [(r"^china x taiwan military clash", True, "um choque militar entre China e Taiwan")],
}
# Peso do mercado na combinação (log-odds), meio a meio nas 3 frentes (decisão do André, 30/11/2026).
# Só a frente Irã tem validação histórica (2025 e 2026); nas outras não houve episódios para testar.
PESO_MERCADO = {"ira-israel": 0.5, "russia-otan": 0.5, "china-taiwan": 0.5}
# Fração dos ataques de um lado só que viram troca de ataques em até 7 dias (o que nós medimos):
AJUSTE_DEFINICAO = {
    # ~3 de cada 4 ataques diretos ao Irã desde 2020 tiveram resposta em até 7 dias
    "ira-israel": 0.75,
    # usos de força entre OTAN e Rússia sem resposta militar: Su-24 abatido pela Turquia (2015) e
    # drones abatidos sobre a Polônia (2025). 0 em 2: estimativa de Jeffreys (0 + 0,5) / (2 + 1)
    "russia-otan": 0.17,
    # sem nenhum caso desde 1958 para estimar: usamos 1/2 (não informativo)
    "china-taiwan": 0.5,
}
MESES = {m: k + 1 for k, m in enumerate(["january", "february", "march", "april", "may", "june", "july",
                                          "august", "september", "october", "november", "december"])}


def _prazo(pergunta, encerra):
    """Data-limite da pergunta (o texto é mais confiável que o campo de encerramento)."""
    q = pergunta.lower()
    m = re.search(r"(" + "|".join(MESES) + r") (\d{1,2})(?:,? (\d{4}))?", q)
    try:
        if m:
            ano = int(m.group(3)) if m.group(3) else int((encerra or "")[:4])
            return datetime(ano, MESES[m.group(1)], int(m.group(2)), 23, 59, tzinfo=timezone.utc)
        if "before 2027" in q:
            return datetime(2026, 12, 31, 23, 59, tzinfo=timezone.utc)
        return datetime.fromisoformat(encerra.replace("Z", "+00:00")) if encerra else None
    except (ValueError, TypeError):
        return None


def mercado_comparavel(candidatos, frente, agora):
    """Mercado mais próximo da nossa pergunta, convertido para 30 dias.

    Entre os tipos da frente, fica o de maior chance (qualquer um dos lados atacar).
    A conversão usa a mesma taxa constante do site: P30 = 1 - (1 - P)^(30/dias).
    """
    melhor = None
    for m in (candidatos or {}).get(frente, []):
        q = (m.get("pergunta") or "").strip()
        if m.get("prob_sim") is None:
            continue
        for padrao, sim_e_ataque, desc in TIPOS_MERCADO.get(frente, []):
            if not re.search(padrao, q.lower()):
                continue
            fim = _prazo(q, m.get("encerra"))
            if not fim:
                break
            dias = (fim - agora).total_seconds() / 86400
            if not 10 <= dias <= 75:
                break
            p = float(m["prob_sim"]) if sim_e_ataque else 1 - float(m["prob_sim"])
            p = min(max(p, 1e-4), 0.9999)
            p30 = 1 - (1 - p) ** (30 / dias)
            cand = {"prob": _arred(p30, 4), "prob_prazo": _arred(p, 4), "ate": fim.date().isoformat(), "dias": round(dias),
                    "texto": f"Chance de {desc} até {fim.day:02d}/{fim.month:02d}: {str(round(p * 100, 1)).replace('.', ',')}%"}
            if melhor is None or p30 > melhor["prob"]:
                melhor = cand
            break
    if melhor:
        peso = PESO_MERCADO.get(frente, 0.0)
        melhor["peso"] = peso
        melhor["ajuste"] = AJUSTE_DEFINICAO.get(frente, 0.5)
        melhor["ajustada"] = _arred(min(max(melhor["prob"] * melhor["ajuste"], 1e-4), 0.9999), 4) if peso else None
        melhor["validado"] = frente == "ira-israel"
    return melhor


def combinar(r, L, se, mercado):
    """Média ponderada em log-odds entre o modelo e o mercado ajustado. Devolve (r, L) atualizados."""
    if not mercado or not mercado.get("peso"):
        return r, L
    w = mercado["peso"]
    Lm = float(logit(mercado["ajustada"]))
    Lc = (1 - w) * L + w * Lm
    p30 = float(sig(Lc))
    lam = lambda_de(min(p30, 0.999999), 30)
    novo = dict(r, p30=_arred(p30), p7=_arred(prob_em(lam, 7)), p1=_arred(prob_em(lam, 1)),
                lo=_arred(sig(Lc - (1 - w) * Z80 * se)), hi=_arred(sig(Lc + (1 - w) * Z80 * se)),
                p30_modelo=r["p30"])
    return novo, Lc


def proxima_coleta(agora):
    for k in range(1, 30):
        h = agora + timedelta(hours=k)
        if h.hour in HORARIOS_UTC:
            return h.replace(minute=23, second=0, microsecond=0)
    return agora + timedelta(hours=6)


def status_fontes(fontes):
    """Categorias genéricas: o site não divulga as fontes pelo nome."""
    cat = {"gdelt": "noticias", "mercado": "mercados", "polymarket": "mercados_previsao",
           "fcdo": "avisos_viagem", "espaco_aereo": "espaco_aereo"}
    out = []
    for nome, st in (fontes or {}).items():
        out.append({"categoria": cat.get(nome.split(":")[0], "outra"), "ativa": bool(st.get("ativa"))})
    return out


def resumo_backtest(r):
    melhor = next((x for x in r["ranking"] if x["config"] == r["melhor"]), r["ranking"][0])
    base = next((x for x in r["ranking"] if x["config"] == r.get("melhor_so_taxa_base")), None)
    return {
        "periodo": r["periodo_teste"], "dias": r["dias_avaliados"], "dias_positivos": r["dias_positivos_30d"],
        "brier30": _arred(melhor["brier_30d"]), "logloss30": _arred(melhor["logloss_30d"]),
        "brier30_base": _arred(base["brier_30d"]) if base else None,
        "logloss30_base": _arred(base["logloss_30d"]) if base else None,
        "calibracao": [{"faixa": c["faixa"], "dias": c["dias"], "prevista": _arred(c["media_prevista"], 4),
                        "observada": _arred(c["frequencia_observada"], 4)} for c in r["calibracao_modelo"]],
        "antes": [{"inicio": a["inicio"], "d7": _arred(a["modelo_7d_antes"], 4), "d1": _arred(a["modelo_1d_antes"], 4),
                   "base": _arred(a["taxa_base_1d_antes"], 4)} for a in r["antes_dos_episodios"]],
    }


def montar(coleta, diario, eventos, ucdp, modelo, historico, agora=None):
    """Devolve (latest, entrada_do_historico) ou levanta ValueError se faltar dado essencial."""
    agora = agora or datetime.now(timezone.utc)
    ult24 = coleta.get("gdelt_ultimas_24h")
    if not ult24 or not ult24.get("_total_eventos"):
        raise ValueError("notícias das últimas 24 horas indisponíveis")
    hoje = agora.date().isoformat()
    hist = {d: v for d, v in diario.items() if d < hoje}
    if len(hist) < MIN_DIAS:
        raise ValueError(f"histórico diário com {len(hist)} dias; mínimo {MIN_DIAS}")
    hist[hoje] = ult24   # a janela das últimas 24 horas faz o papel do dia de hoje

    pv = prever_tabela(hist, eventos, ucdp, modelo)
    frentes = []
    entrada = {"em": agora.isoformat(timespec="seconds"), "frentes": {}}
    serie_hist = {}
    for e in historico or []:
        for f, v in e.get("frentes", {}).items():
            serie_hist.setdefault(f, {})[e["em"][:10]] = v   # fica a última previsão de cada dia

    for f in FRENTES:
        t = pv[f]
        i = len(t["datas"]) - 1
        if not t["valido"][i]:
            raise ValueError(f"sinais de {f} incompletos")
        r = resumo_dia(t, i)
        mercado = mercado_comparavel(coleta.get("polymarket_candidatos"), f, agora)
        L_modelo = float(t["L"][i])
        r, L_final = combinar(r, L_modelo, float(t["se"][i]), mercado)
        x = t["X"][i]
        contrib_sinal = x * modelo["w"]
        grupos = {}
        for nome, c in zip(modelo["nomes"], contrib_sinal):
            g = SINAIS[nome][0]
            grupos[g] = grupos.get(g, 0.0) + float(c)
        contrib = [[g, GRUPOS_TXT[g], round(v, 4)] for g, v in grupos.items()]
        contrib.append(["Ajuste geral do modelo", "correção média aprendida no teste com o passado", round(float(modelo["b"]), 4)])
        if L_final != L_modelo:
            contrib.append(["Mercado de previsão", "combinação com o mercado, ajustado à nossa definição", round(L_final - L_modelo, 4)])
        ordem = np.argsort(-np.abs(contrib_sinal))[:3]
        fatores = [frase_sinal(modelo["nomes"][k], float(x[k]), float(contrib_sinal[k])) for k in ordem]

        ativo = bool(t["ativo"][i])
        ev_ativo = next((e for e in eventos.get(f, []) if e["inicio"] <= hoje <= e["fim"]), None) if ativo else None
        estado = "GUERRA" if ativo else estado_de(r["p30"])

        s = dict(serie_hist.get(f, {}))
        s[hoje] = r
        dias = sorted(d for d in s if d > (agora.date() - timedelta(days=90)).isoformat())
        serie = [{"d": d, **{k: s[d][k] for k in ("p30", "p7", "p1", "lo", "hi")}} for d in dias]
        semana = (agora.date() - timedelta(days=7)).isoformat()
        ant = [d for d in sorted(s) if d <= semana]
        delta7 = r["p30"] - s[ant[-1]]["p30"] if ant else None

        frentes.append({
            "id": f, **INFO[f], **r,
            "lambda": _arred(lambda_de(min(r["p30"], 0.999999), 30), 7),
            "L": _arred(L_final, 4), "estado": estado,
            "guerra": {"inicio": ev_ativo["inicio"], "dias": (agora.date() - date.fromisoformat(ev_ativo["inicio"])).days + 1} if ev_ativo else None,
            "contrib": contrib, "fatores": fatores,
            "sinais": {n: _arred(float(v), 3) for n, v in zip(modelo["nomes"], x)},
            "mercado": mercado,
            "validado": any(True for _ in eventos.get(f, [])),
            "delta7": _arred(delta7), "serie": serie,
        })
        entrada["frentes"][f] = {**r, "estado": estado}

    latest = {
        "versao": VERSAO,
        "gerado_em": agora.isoformat(timespec="seconds"),
        "proxima_coleta": proxima_coleta(agora).isoformat(timespec="seconds"),
        "dados_ate": coleta.get("gdelt_ultimas_24h_ate") or coleta.get("gerado_em"),
        "fontes": status_fontes(coleta.get("fontes")),
        "frentes": frentes,
        "eventos": {f: [{"inicio": e["inicio"], "fim": e["fim"]} for e in eventos.get(f, [])] for f in FRENTES},
        "backtest": resumo_backtest(modelo["resultado"]),
    }
    return latest, entrada


def validar(latest):
    """Confere o que o site precisa antes de publicar. Levanta ValueError se algo estiver errado."""
    assert_ = lambda c, m: (_ for _ in ()).throw(ValueError(m)) if not c else None
    assert_(latest.get("versao") == VERSAO, "versão")
    assert_(len(latest.get("frentes", [])) == len(FRENTES), "número de frentes")
    for f in latest["frentes"]:
        for k in ("p1", "p7", "p30", "lo", "hi", "prior30"):
            v = f.get(k)
            assert_(isinstance(v, (int, float)) and 0 <= v <= 1, f"{f['id']}.{k} fora de [0, 1]")
        assert_(f["p1"] <= f["p7"] <= f["p30"], f"{f['id']}: horizontes incoerentes")
        assert_(f["lo"] <= f["p30"] <= f["hi"], f"{f['id']}: intervalo incoerente")
        assert_(f["estado"] in {n for n, _ in FAIXAS} | {"GUERRA"}, f"{f['id']}: estado")


def retroativo(hist_gdelt, eventos, ucdp, modelo, dias=90):
    """Recalcula, com o modelo atual, a previsão de cada um dos últimos `dias` dias.

    Serve só para o gráfico começar com 90 dias. Essas entradas ficam marcadas
    como "retroativo" e não entram na conferência de acertos: foram feitas
    depois do fato, com pesos que já tinham visto parte desse período.
    """
    ultimos = sorted(hist_gdelt)[-(dias + MIN_DIAS + 5):]
    pv = prever_tabela({d: hist_gdelt[d] for d in ultimos}, eventos, ucdp, modelo)
    saida = []
    for i in range(len(ultimos) - dias, len(ultimos)):
        e = {"em": ultimos[i] + "T23:59:00+00:00", "retroativo": True, "frentes": {}}
        for f in FRENTES:
            r = resumo_dia(pv[f], i)
            e["frentes"][f] = {**r, "estado": "GUERRA" if pv[f]["ativo"][i] else estado_de(r["p30"])}
        saida.append(e)
    return saida


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dados", default="dados")
    ap.add_argument("--site", default="site")
    ap.add_argument("--retroativo", help="historico_gdelt.json: preenche os 90 dias anteriores (uso único)")
    a = ap.parse_args()

    coleta = _ler(os.path.join(a.dados, "coleta.json"), {})
    diario = _ler(os.path.join(a.dados, "gdelt_diario_v3.json"), {})
    eventos = _ler(os.path.join(AQUI, "eventos.json"))
    ucdp = _ler(os.path.join(AQUI, "modelo", "ucdp_anos.json"))
    modelo = carregar_modelo()
    caminho_hist = os.path.join(a.site, "data", "history.json")
    historico = _ler(caminho_hist, [])
    if a.retroativo:
        ret = retroativo(_ler(a.retroativo), eventos, ucdp, modelo)
        historico = ret + [e for e in historico if not e.get("retroativo")]
        print(f"{len(ret)} dias retroativos recalculados")

    try:
        latest, entrada = montar(coleta, diario, eventos, ucdp, modelo, historico)
        validar(latest)
    except (ValueError, KeyError) as e:
        print(f"ERRO: previsão não publicada ({e}). O site mantém a última versão válida.")
        sys.exit(2)

    historico.append(entrada)
    _gravar(caminho_hist, historico, compacto=True)
    _gravar(os.path.join(a.site, "data", "latest.json"), latest)
    atualizar_html_estatico(os.path.join(a.site, "index.html"), latest)
    for f in latest["frentes"]:
        print(f"{f['nome']}: 30d {f['p30']:.2%} | 7d {f['p7']:.2%} | 24h {f['p1']:.3%} | {f['estado']}")
    falhas = [x["categoria"] for x in latest["fontes"] if not x["ativa"]]
    if falhas:
        print("FONTES COM FALHA: " + ", ".join(sorted(set(falhas))))
        sys.exit(3)


NOME_ESTADO = {"ESTAVEL": "ESTÁVEL", "ATENCAO": "ATENÇÃO", "TENSAO": "TENSÃO", "ALERTA": "ALERTA",
               "MAXIMO": "ALERTA MÁXIMO", "GUERRA": "GUERRA ATIVA"}


def _pct(p):
    v = p * 100
    if v < 0.1:
        return "menos de 0,1%"
    return (f"{v:.1f}" if v < 10 else f"{v:.0f}").replace(".", ",") + "%"


def atualizar_html_estatico(caminho, latest):
    """Reescreve o resumo em HTML puro (para buscadores e quem não roda JavaScript)."""
    try:
        with open(caminho, encoding="utf-8") as f:
            html = f.read()
    except FileNotFoundError:
        return
    g = datetime.fromisoformat(latest["gerado_em"]) - timedelta(hours=3)
    itens = "\n".join(
        f'      <li class="card st-{f["estado"]}"><h3>{f["nome"]}</h3><span class="chip st-{f["estado"]}">'
        f'<span class="glyph" aria-hidden="true"></span>{NOME_ESTADO[f["estado"]]}</span>'
        f'<p>{_pct(f["p30"])} de chance de troca de ataques diretos em 30 dias.</p></li>'
        for f in latest["frentes"])
    bloco = (f'<!--ESTATICO-INICIO-->\n    <span class="tag">Atualizado em {g:%d/%m/%Y}, {g:%H:%M} de Brasília</span>\n'
             f'    <ul class="cards" style="list-style:none;padding:0;margin:0">\n{itens}\n    </ul>\n    <!--ESTATICO-FIM-->')
    novo = re.sub(r"<!--ESTATICO-INICIO-->.*?<!--ESTATICO-FIM-->", bloco, html, flags=re.S)
    if novo != html:
        tmp = caminho + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            f.write(novo)
        os.replace(tmp, caminho)


if __name__ == "__main__":
    main()
