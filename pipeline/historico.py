"""Monta o histórico diário para o backtest (GDELT desde 2018 e mercados).

Uso:
    python -m pipeline.historico --desde 2018-01-01 --saida dados

É retomável: dias já presentes no arquivo não são baixados de novo.
"""
import argparse
import json
import os
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import date, datetime, timedelta, timezone

from .config import FRENTES, MERCADOS
from .fontes import fcdo, gdelt, ucdp
from .util import baixar


def _ler(c):
    try:
        with open(c, encoding="utf-8") as f:
            return json.load(f)
    except (FileNotFoundError, json.JSONDecodeError):
        return {}


def _gravar(c, obj):
    with open(c + ".tmp", "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, separators=(",", ":"))
    os.replace(c + ".tmp", c)


def _dia(d):
    """Arquivo diário do GDELT 1.0; se faltar (houve lacunas em 2022, 2023 e 2025),
    monta o dia com os 96 arquivos de 15 minutos do GDELT 2.0."""
    try:
        return gdelt.coletar_dia_v1(d)
    except Exception:
        r = gdelt.coletar_dia(d)
        r.pop("_arquivos", None)
        return r


def historico_gdelt(caminho, desde, threads=16):
    hist = _ler(caminho)
    ontem = datetime.now(timezone.utc).date() - timedelta(days=1)
    dias = [(desde + timedelta(days=i)).isoformat() for i in range((ontem - desde).days + 1)]
    faltam = [d for d in dias if d not in hist]
    print(f"GDELT: {len(hist)} dias já salvos, {len(faltam)} a baixar", flush=True)
    falhas = []
    with ThreadPoolExecutor(max_workers=threads) as ex:
        futs = {ex.submit(_dia, date.fromisoformat(d)): d for d in faltam}
        for n, fu in enumerate(as_completed(futs), 1):
            d = futs[fu]
            try:
                hist[d] = fu.result()
            except Exception as e:
                falhas.append((d, str(e)[:120]))
            if n % 200 == 0:
                _gravar(caminho, hist)
                print(f"  {n}/{len(faltam)} ({len(falhas)} falhas)", flush=True)
    _gravar(caminho, dict(sorted(hist.items())))
    print(f"GDELT: {len(hist)} dias no total; falhas: {len(falhas)}", flush=True)
    for d, e in falhas[:20]:
        print("   ", d, e)
    return falhas


def historico_mercados(caminho):
    saida = {}
    for chave, cfg in MERCADOS.items():
        try:
            j = baixar(f"https://query1.finance.yahoo.com/v8/finance/chart/{cfg['yahoo']}?period1=1483228800&period2={int(datetime.now(timezone.utc).timestamp())}&interval=1d", timeout=60).json()
            res = j["chart"]["result"][0]
            fech = res["indicators"]["quote"][0]["close"]
            saida[chave] = {datetime.fromtimestamp(t, timezone.utc).date().isoformat(): round(v, 4)
                            for t, v in zip(res["timestamp"], fech) if v is not None and t >= 1483228800}
            print(f"Mercado {chave}: {len(saida[chave])} dias", flush=True)
        except Exception as e:
            print(f"Mercado {chave}: FALHA {e}", flush=True)
    _gravar(caminho, saida)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--desde", default="2018-01-01")
    ap.add_argument("--saida", default="dados")
    a = ap.parse_args()
    os.makedirs(a.saida, exist_ok=True)
    historico_mercados(os.path.join(a.saida, "historico_mercados.json"))
    try:
        _gravar(os.path.join(a.saida, "historico_fcdo.json"), fcdo.coletar())
        print("FCDO: ok", flush=True)
    except Exception as e:
        print(f"FCDO: FALHA {e}", flush=True)
    try:
        anos = {f: ucdp.anos_ativos(x, y) for f, (x, y) in FRENTES.items()}
        _gravar(os.path.join(a.saida, "historico_ucdp.json"), anos)
        print(f"UCDP: {anos}", flush=True)
    except Exception as e:
        print(f"UCDP: FALHA {e}", flush=True)
    historico_gdelt(os.path.join(a.saida, "historico_gdelt.json"), date.fromisoformat(a.desde))


if __name__ == "__main__":
    main()
