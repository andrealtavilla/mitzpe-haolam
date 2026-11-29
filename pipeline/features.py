"""Features: quanto cada sinal se afasta do normal.

O que importa não é o valor absoluto (o GDELT cresce e encolhe com o volume
de notícias), e sim o desvio em relação à própria frente nos últimos 90 dias.
"""
import math
import statistics

METRICAS_GDELT = {
    "ameacas_13": "Ameaças (CAMEO 13x)",
    "postura_15": "Movimentação militar (CAMEO 15x)",
    "forca_18_20": "Uso de força (CAMEO 18x a 20x)",
    "eventos": "Total de eventos entre as partes",
    "artigos": "Volume de cobertura (artigos)",
    "tom_medio": "Tom médio das notícias",
    "goldstein_medio": "Escala Goldstein média",
}

NOMES_FRENTE = {"ira-israel": "Irã e Israel/EUA", "russia-otan": "Rússia e OTAN", "china-taiwan": "China e Taiwan"}


def zscore(valor, base):
    """z = (valor - média) / desvio, usando a linha de base.

    Devolve None se a base for curta demais (< 14 pontos) ou sem variação.
    """
    base = [b for b in base if b is not None]
    if valor is None or len(base) < 14:
        return None
    media = statistics.fmean(base)
    desvio = statistics.pstdev(base)
    if desvio == 0:
        return None
    return (valor - media) / desvio


def razao(valor, base):
    """Quantas vezes o valor está acima da média (só para contagens)."""
    base = [b for b in base if b is not None]
    if valor is None or not base:
        return None
    media = statistics.fmean(base)
    return valor / media if media > 0 else None


CONTAGENS = ("ameacas_13", "postura_15", "forca_18_20", "eventos", "artigos")


def _valor(janela, frente, m):
    """Contagens viram taxa por 10 mil eventos do mundo inteiro na mesma janela.

    Sem isso, todo fim de semana pareceria "calmo" (o volume total de notícias
    cai) e qualquer mudança no tamanho do GDELT viraria sinal falso.
    """
    v = janela[frente][m]
    if m in CONTAGENS:
        total = janela.get("_total_eventos") or 0
        return v / total * 10000 if total else None
    return v


def features_gdelt(diario, ultimas_24h, frente, janela=90):
    """Compara as últimas 24h de uma frente com os últimos `janela` dias."""
    dias = [d for d in sorted(diario)[-janela:] if isinstance(diario[d].get(frente), dict)]
    saida = {}
    for m in METRICAS_GDELT:
        base = [_valor(diario[d], frente, m) for d in dias]
        v = _valor(ultimas_24h, frente, m)
        z = zscore(v, base)
        r = razao(v, base) if m not in ("tom_medio", "goldstein_medio") else None
        saida[m] = {
            "bruto_24h": ultimas_24h[frente][m],
            "valor_24h": round(v, 4) if v is not None else None,
            "media_base": round(statistics.fmean([b for b in base if b is not None]), 3) if base else None,
            "z": round(z, 2) if z is not None else None,
            "razao": round(r, 2) if r is not None else None,
            "dias_base": len(base),
        }
    return saida


def features_mercado(serie, janela=90):
    """Retorno do último dia e seu z-score contra os retornos diários recentes."""
    datas = sorted(serie)
    if len(datas) < 16:
        return None
    precos = [serie[d] for d in datas]
    rets = [math.log(precos[i] / precos[i - 1]) for i in range(1, len(precos)) if precos[i - 1] > 0]
    ultimo = rets[-1]
    z = zscore(ultimo, rets[-janela - 1:-1])
    return {
        "data": datas[-1],
        "fechamento": precos[-1],
        "variacao_1d_pct": round((math.exp(ultimo) - 1) * 100, 2),
        "z": round(z, 2) if z is not None else None,
    }


def _num(x, casas=1):
    return f"{x:.{casas}f}".replace(".", ",")


def frases(feat, frente, n=3):
    """Os n sinais que mais se afastaram do normal, em português simples."""
    itens = [(m, f) for m, f in feat.items() if f["z"] is not None]
    itens.sort(key=lambda x: -abs(x[1]["z"]))
    nome = NOMES_FRENTE[frente]
    saida = []
    for m, f in itens[:n]:
        rotulo = METRICAS_GDELT[m]
        if f["razao"] is not None:
            if f["razao"] >= 1:
                txt = f"{rotulo} entre {nome}: {_num(f['razao'])}× acima do normal de 90 dias"
            elif f["razao"] > 0:
                txt = f"{rotulo} entre {nome}: {round((1 - f['razao']) * 100)}% abaixo do normal de 90 dias"
            else:
                txt = f"{rotulo} entre {nome}: nenhum registro nas últimas 24 horas"
        else:
            direcao = "acima" if f["z"] > 0 else "abaixo"
            txt = f"{rotulo} entre {nome}: {_num(abs(f['z']))} desvios {direcao} do normal"
        saida.append({"metrica": m, "z": f["z"], "texto": txt})
    return saida
