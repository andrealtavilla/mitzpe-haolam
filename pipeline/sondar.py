"""Testa fontes candidatas: se respondem de graça e quanto histórico oferecem.

Uso: python -m pipeline.sondar > dados/sondagem.json
"""
import json
import os

from .util import baixar


def tentar(nome, fn):
    try:
        return {"fonte": nome, "ok": True, **fn()}
    except Exception as e:
        return {"fonte": nome, "ok": False, "erro": str(e)[:300]}


def opensky():
    j = baixar("https://opensky-network.org/api/states/all", params={"lamin": 25, "lomin": 44, "lamax": 40, "lomax": 63}, timeout=60).json()
    return {"avioes_sobre_o_ira_agora": len(j.get("states") or []), "nota": "API pública só dá o estado atual; histórico exige conta de pesquisa"}


def eua_avisos():
    j = baixar("https://cadataapi.state.gov/api/TravelAdvisories", timeout=60).json()
    alvo = [x for x in j if any(k in json.dumps(x) for k in ("Iran", "Israel", "Russia", "China", "Taiwan"))]
    return {"total_paises": len(j), "exemplo": json.dumps(alvo[:2])[:800]}


def eua_wayback():
    r = baixar("http://web.archive.org/cdx/search/cdx", params={
        "url": "travel.state.gov/content/travel/en/traveladvisories/traveladvisories/israel-the-west-bank-and-gaza-travel-advisory.html",
        "output": "json", "from": "2018", "collapse": "digest", "fl": "timestamp"}, timeout=90).json()
    return {"versoes_distintas_desde_2018": max(0, len(r) - 1), "primeira": r[1] if len(r) > 1 else None, "ultima": r[-1] if len(r) > 1 else None}


def uk_fcdo():
    out = {}
    for pais in ("israel", "iran", "russia", "taiwan", "china"):
        j = baixar(f"https://www.gov.uk/api/content/foreign-travel-advice/{pais}", timeout=60).json()
        ch = (j.get("details") or {}).get("change_history") or []
        out[pais] = {"mudancas": len(ch), "mais_antiga": ch[-1]["public_timestamp"] if ch else None,
                     "ultima": ch[0] if ch else None}
    return {"paises": out}


def firms():
    chave = os.environ.get("FIRMS_MAP_KEY")
    if not chave:
        r = baixar("https://firms.modaps.eosdis.nasa.gov/api/area/", timeout=60)
        return {"nota": "precisa de MAP_KEY gratuita", "status_pagina": r.status_code}
    t = baixar(f"https://firms.modaps.eosdis.nasa.gov/api/area/csv/{chave}/VIIRS_SNPP_SP/44,25,63,40/1/2020-01-08", timeout=90).text
    return {"linhas_exemplo": len(t.splitlines())}


def ucdp():
    out = {}
    for v in ("25.1", "24.1"):
        tag = v.replace(".", "")
        for url in (f"https://ucdp.uu.se/downloads/dyadic/ucdp-dyadic-{tag}-csv.zip",):
            try:
                r = baixar(url, timeout=120)
                out[v] = {"url": url, "bytes": len(r.content)}
            except Exception as e:
                out[v] = {"url": url, "erro": str(e)[:150]}
    try:
        r = baixar("https://ucdpapi.pcr.uu.se/api/gedevents/25.1", params={"pagesize": 1}, timeout=60)
        out["api"] = {"status": r.status_code, "trecho": r.text[:200]}
    except Exception as e:
        out["api"] = {"erro": str(e)[:200]}
    return out


def acled():
    r = baixar("https://acleddata.com/api/acled/read", params={"limit": 1}, timeout=60)
    return {"status": r.status_code, "trecho": r.text[:300]}


if __name__ == "__main__":
    res = [tentar(n, f) for n, f in [("opensky", opensky), ("eua_avisos_api", eua_avisos), ("eua_avisos_wayback", eua_wayback),
                                      ("reino_unido_fcdo", uk_fcdo), ("nasa_firms", firms), ("ucdp", ucdp), ("acled", acled)]]
    print(json.dumps(res, ensure_ascii=False, indent=1))
