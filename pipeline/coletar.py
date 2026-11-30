"""Executa a coleta completa e grava os resultados em dados/.

Uso:
    python -m pipeline.coletar --dias 90

Nenhuma fonte fora do ar derruba o pipeline: a falha fica registrada em
dados/coleta.json e o resto continua.
"""
import argparse
import json
import os
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import date, datetime, timedelta, timezone

from .config import FRENTES, JANELA_BASE
from .features import features_gdelt, features_mercado, frases
from .fontes import espaco_aereo, fcdo, gdelt, mercados, polymarket
from .util import Registro


def _ler(caminho, padrao):
    try:
        with open(caminho, encoding="utf-8") as f:
            return json.load(f)
    except (FileNotFoundError, json.JSONDecodeError):
        return padrao


def _gravar(caminho, obj):
    tmp = caminho + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=1)
    os.replace(tmp, caminho)  # gravação atômica: nunca deixa arquivo pela metade


def atualizar_diario(caminho, dias, reg):
    """Baixa os dias que faltam no histórico diário do GDELT."""
    diario = _ler(caminho, {})
    hoje = datetime.now(timezone.utc).date()
    alvo = [(hoje - timedelta(days=i)).isoformat() for i in range(1, dias + 1)]
    faltam = [d for d in alvo if d not in diario]
    erros = []
    with ThreadPoolExecutor(max_workers=12) as ex:
        futs = {ex.submit(gdelt.coletar_dia, date.fromisoformat(d)): d for d in faltam}
        for fu in as_completed(futs):
            d = futs[fu]
            try:
                diario[d] = fu.result()
            except Exception as e:
                erros.append(f"{d}: {e}")
    # mantém só a janela necessária
    diario = {d: diario[d] for d in sorted(diario)[-(dias + 5):]}
    _gravar(caminho, diario)
    if diario:
        reg.ok("gdelt:diario", f"{len(diario)} dias no histórico; {len(faltam) - len(erros)} baixados agora; {len(erros)} falhas")
    else:
        reg.falha("gdelt:diario", "; ".join(erros[:5]))
    return diario, erros


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dias", type=int, default=JANELA_BASE)
    ap.add_argument("--saida", default="dados")
    a = ap.parse_args()
    os.makedirs(a.saida, exist_ok=True)
    reg = Registro()
    inicio = datetime.now(timezone.utc)

    diario, erros_diario = atualizar_diario(os.path.join(a.saida, "gdelt_diario_v3.json"), a.dias, reg)

    ult24 = None
    try:
        ult24, ok, total, ts = gdelt.coletar_ultimas_24h()
        reg.ok("gdelt:24h", f"{ok} de {total} arquivos de 15 min; último {ts}")
    except Exception as e:
        reg.falha("gdelt:24h", e)

    feat = {}
    for f in FRENTES:
        if ult24 and diario:
            fg = features_gdelt(diario, ult24, f, JANELA_BASE)
            feat[f] = {"gdelt": fg, "principais": frases(fg, f)}

    series = mercados.coletar(reg)
    feat_merc = {k: features_mercado(v) for k, v in series.items()}

    poly = polymarket.buscar_candidatos(reg)
    aereo = espaco_aereo.coletar(reg)
    avisos = fcdo.coletar(reg)

    saida = {
        "gerado_em": inicio.isoformat(timespec="seconds"),
        "duracao_s": round((datetime.now(timezone.utc) - inicio).total_seconds(), 1),
        "fontes": reg.fontes,
        "gdelt_ultimas_24h": ult24,
        "features": feat,
        "mercados": feat_merc,
        "polymarket_candidatos": poly,
        "espaco_aereo": aereo,
        "avisos_reino_unido": avisos,
        "erros_gdelt_diario": erros_diario[:20],
    }
    _gravar(os.path.join(a.saida, "coleta.json"), saida)
    # histórico próprio do espaço aéreo: uma linha por coleta
    hist_aereo = _ler(os.path.join(a.saida, "historico_espaco_aereo.json"), [])
    hist_aereo.append({"em": saida["gerado_em"], **aereo})
    _gravar(os.path.join(a.saida, "historico_espaco_aereo.json"), hist_aereo[-4000:])
    _gravar(os.path.join(a.saida, "mercados_series.json"), series)

    print(f"Coleta concluída em {saida['duracao_s']} s")
    for nome, st in reg.fontes.items():
        print(f"  {'OK ' if st['ativa'] else 'FALHA'} {nome}: {st['detalhe']}")


if __name__ == "__main__":
    main()
