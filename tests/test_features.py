from pipeline.features import features_mercado, frases, razao, zscore


def test_zscore_basico():
    base = [10, 12, 8] * 5
    assert zscore(10, base) == 0
    assert zscore(20, base) > 3


def test_zscore_base_curta_ou_constante():
    assert zscore(5, [1, 2, 3]) is None
    assert zscore(5, [2] * 30) is None


def test_razao():
    assert razao(30, [10] * 20) == 3
    assert razao(5, [0] * 20) is None


def test_mercado_precisa_de_historico():
    assert features_mercado({"2026-01-01": 1.0}) is None
    serie = {f"2026-01-{i:02d}": 100 + (i % 3) for i in range(1, 31)}
    f = features_mercado(serie)
    assert f["data"] == "2026-01-30" and f["fechamento"] == 100 + (30 % 3)


def test_frases_ordenam_por_desvio():
    feat = {
        "ameacas_13": {"z": 4.1, "razao": 3.2},
        "postura_15": {"z": 0.5, "razao": 1.1},
        "tom_medio": {"z": -2.0, "razao": None},
        "forca_18_20": {"z": None, "razao": None},
    }
    out = frases(feat, "ira-israel")
    assert [x["metrica"] for x in out] == ["ameacas_13", "tom_medio", "postura_15"]
    assert "3,2× acima" in out[0]["texto"]
    assert "—" not in " ".join(x["texto"] for x in out)


def test_normaliza_pelo_volume_global():
    from pipeline.features import features_gdelt
    dia = lambda n, tot: {"_total_eventos": tot, "ira-israel": {"ameacas_13": n, "postura_15": 0, "forca_18_20": 0,
                          "eventos": n, "artigos": n, "tom_medio": -2.0 + (n % 3) * .1, "goldstein_medio": 0.0}}
    # base: 10 ameaças em 100 mil eventos, oscilando um pouco
    diario = {f"2026-01-{i:02d}": dia(10 + (i % 3), 100000) for i in range(1, 31)}
    # fim de semana: metade do volume global e metade das ameaças => taxa igual
    feat = features_gdelt(diario, dia(5, 50000), "ira-israel")
    assert abs(feat["ameacas_13"]["z"]) < 1.5
    assert feat["ameacas_13"]["bruto_24h"] == 5


def test_frase_abaixo_em_porcentagem():
    out = frases({"ameacas_13": {"z": -2.0, "razao": 0.25}}, "ira-israel")
    assert "75% abaixo" in out[0]["texto"]
