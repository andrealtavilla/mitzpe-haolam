import random
from datetime import date, datetime, timedelta, timezone

import pytest

from pipeline import publicar
from pipeline.config import FRENTES


def _dia(r):
    d = {"_total_eventos": 50000 + r.randint(-3000, 3000)}
    for f in FRENTES:
        d[f] = {"eventos": r.randint(150, 250), "ameacas_13": r.randint(3, 9), "postura_15": r.randint(0, 4),
                "forca_18_20": r.randint(10, 40), "artigos": r.randint(500, 900),
                "goldstein_medio": r.uniform(-1, 1), "tom_medio": r.uniform(-4, -2)}
    return d


@pytest.fixture
def cenario():
    r = random.Random(1)
    agora = datetime(2026, 11, 30, 6, 30, tzinfo=timezone.utc)
    diario = {(agora.date() - timedelta(days=k)).isoformat(): _dia(r) for k in range(1, 101)}
    coleta = {"gdelt_ultimas_24h": _dia(r), "fontes": {"gdelt:24h": {"ativa": True}, "mercado:brent": {"ativa": False}},
              "polymarket_candidatos": {"ira-israel": [
                  {"pergunta": "Israel x Iran ceasefire continues through December 31?", "prob_sim": 0.8, "encerra": "2026-12-31T20:29:00Z"},
                  {"pergunta": "Israel x Iran ceasefire continues through November 30?", "prob_sim": 0.99, "encerra": "2026-11-30T20:29:00Z"}]}}
    eventos = {"ira-israel": [{"inicio": "2025-06-13", "fim": "2025-06-24"}], "russia-otan": [], "china-taiwan": []}
    ucdp = {"ira-israel": [2020], "russia-otan": [], "china-taiwan": [1958]}
    return coleta, diario, eventos, ucdp, agora


def test_montar_e_validar(cenario):
    coleta, diario, eventos, ucdp, agora = cenario
    latest, entrada = publicar.montar(coleta, diario, eventos, ucdp, publicar.carregar_modelo(), [], agora)
    publicar.validar(latest)
    assert latest["proxima_coleta"] == "2026-11-30T12:23:00+00:00"
    ira = latest["frentes"][0]
    mk = ira["mercado"]
    assert mk["ate"] == "2026-12-31" and abs(mk["prob_prazo"] - 0.2) < 1e-9
    assert abs(mk["prob"] - (1 - 0.8 ** (30 / mk["dias"]))) < 0.01      # convertido para 30 dias
    # combinação meio a meio em log-odds com o mercado ajustado pela definição
    from pipeline.modelo.logit import logit as lg, sig as sg
    esperado = sg(0.5 * lg(ira["p30_modelo"]) + 0.5 * lg(mk["ajustada"]))
    assert abs(ira["p30"] - esperado) < 2e-3 and ira["p1"] <= ira["p7"] <= ira["p30"]
    assert latest["frentes"][1]["mercado"] is None
    assert all(len(f["fatores"]) == 3 for f in latest["frentes"])
    assert set(entrada["frentes"]) == set(FRENTES)
    # nenhuma fonte aparece pelo nome
    assert all(set(x) == {"categoria", "ativa"} for x in latest["fontes"])


def test_sem_24h_nao_publica(cenario):
    coleta, diario, eventos, ucdp, agora = cenario
    coleta["gdelt_ultimas_24h"] = None
    with pytest.raises(ValueError):
        publicar.montar(coleta, diario, eventos, ucdp, publicar.carregar_modelo(), [], agora)


def test_historico_curto_nao_publica(cenario):
    coleta, diario, eventos, ucdp, agora = cenario
    curto = dict(sorted(diario.items())[-50:])
    with pytest.raises(ValueError):
        publicar.montar(coleta, curto, eventos, ucdp, publicar.carregar_modelo(), [], agora)


def test_guerra_ativa_so_por_evento(cenario):
    coleta, diario, eventos, ucdp, agora = cenario
    eventos["russia-otan"] = [{"inicio": "2026-11-28", "fim": "2026-12-05"}]
    latest, _ = publicar.montar(coleta, diario, eventos, ucdp, publicar.carregar_modelo(), [], agora)
    ru = latest["frentes"][1]
    assert ru["estado"] == "GUERRA" and ru["guerra"]["dias"] == 3
    assert latest["frentes"][2]["estado"] != "GUERRA"


def test_frases_sem_travessao():
    for nome in publicar.SINAIS:
        for z in (-4, -1.5, 0, 2.5):
            d, t = publicar.frase_sinal(nome, z, z * 0.1)
            assert "—" not in t and d in ("up", "down", "flat")


def test_validar_recusa_horizonte_incoerente(cenario):
    coleta, diario, eventos, ucdp, agora = cenario
    latest, _ = publicar.montar(coleta, diario, eventos, ucdp, publicar.carregar_modelo(), [], agora)
    latest["frentes"][0]["p1"] = 0.9
    with pytest.raises(ValueError):
        publicar.validar(latest)


def test_sem_mercado_fica_so_o_modelo(cenario):
    coleta, diario, eventos, ucdp, agora = cenario
    coleta["polymarket_candidatos"] = {}
    latest, _ = publicar.montar(coleta, diario, eventos, ucdp, publicar.carregar_modelo(), [], agora)
    assert all("p30_modelo" not in f for f in latest["frentes"])


def test_prazo_pelo_texto():
    from datetime import datetime, timezone
    d = publicar._prazo("US strikes Iran by February 28, 2026?", "2026-01-31T00:00:00Z")
    assert d.date().isoformat() == "2026-02-28"
    assert publicar._prazo("Israel x Iran ceasefire continues through December 31?", "2026-12-31T20:29:00Z").month == 12
