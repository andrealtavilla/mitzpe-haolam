"""Tráfego aéreo civil sobre cada região (OpenSky, API pública e gratuita).

Só existe o "agora" de graça, então gravamos uma contagem a cada coleta
para montar o nosso próprio histórico. Este sinal NÃO entra no modelo até
termos meses de dados para testá-lo no backtest.
"""
from ..util import baixar

URL = "https://opensky-network.org/api/states/all"

# Caixas (lat_min, lon_min, lat_max, lon_max) de cada região
REGIOES = {
    "ira-israel": {"ira": (25, 44, 40, 63), "israel": (29.4, 34.2, 33.4, 35.9)},
    "russia-otan": {"baltico": (53.5, 19, 60, 28.5), "polonia_leste": (49, 21, 54.5, 24.2)},
    "china-taiwan": {"estreito_taiwan": (21.5, 117.5, 26.5, 122.5)},
}


def coletar(registro):
    saida, erros = {}, []
    for frente, caixas in REGIOES.items():
        saida[frente] = {}
        for nome, (la0, lo0, la1, lo1) in caixas.items():
            try:
                j = baixar(URL, params={"lamin": la0, "lomin": lo0, "lamax": la1, "lomax": lo1}, timeout=60).json()
                # só aeronaves no ar (índice 8 = on_ground)
                saida[frente][nome] = sum(1 for s in (j.get("states") or []) if not s[8])
            except Exception as e:
                erros.append(f"{nome}: {e}")
                saida[frente][nome] = None
    if any(v is not None for c in saida.values() for v in c.values()):
        registro.ok("espaco_aereo", "contagem atual gravada (sem peso no modelo)" + (f"; {len(erros)} falhas" if erros else ""))
    else:
        registro.falha("espaco_aereo", "; ".join(erros))
    return saida
