from pipeline.fontes.gdelt import agregar_linhas, finalizar, frente_do_evento


def linha(a1, a2, raiz, gold="-5", artigos="4", tom="-3.5"):
    c = [""] * 61
    c[7], c[17], c[28], c[30], c[33], c[34] = a1, a2, raiz, gold, artigos, tom
    return c


def test_frente_nas_duas_direcoes():
    assert frente_do_evento("IRN", "ISR") == "ira-israel"
    assert frente_do_evento("USA", "IRN") == "ira-israel"
    assert frente_do_evento("RUS", "POL") == "russia-otan"
    assert frente_do_evento("TWN", "CHN") == "china-taiwan"


def test_mesmo_lado_ou_vazio_nao_conta():
    assert frente_do_evento("ISR", "USA") is None
    assert frente_do_evento("IRN", "") is None
    assert frente_do_evento("IRN", "IRN") is None
    assert frente_do_evento("BRA", "ARG") is None


def test_eua_conta_em_duas_frentes_conforme_o_par():
    assert frente_do_evento("USA", "IRN") == "ira-israel"
    assert frente_do_evento("USA", "RUS") == "russia-otan"


def test_agregacao():
    linhas = [linha("IRN", "ISR", "13"), linha("ISR", "IRN", "19", gold="-10"),
              linha("IRN", "USA", "15"), linha("CHN", "TWN", "04", gold="2"), ["curta"]]
    r = finalizar(agregar_linhas(linhas))
    ii = r["ira-israel"]
    assert ii["eventos"] == 3 and ii["ameacas_13"] == 1 and ii["forca_18_20"] == 1 and ii["postura_15"] == 1
    assert ii["goldstein_medio"] == round((-5 - 10 - 5) / 3, 3)
    assert r["china-taiwan"]["eventos"] == 1
    assert r["russia-otan"]["eventos"] == 0 and r["russia-otan"]["tom_medio"] is None
