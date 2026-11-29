import math

import pytest

from pipeline.modelo.horizontes import horizontes, lambda_de, prob_em


@pytest.mark.parametrize("p30", [0.0, 0.001, 0.02, 0.12, 0.5, 0.99])
def test_monotonicidade(p30):
    h = horizontes(p30)
    assert h["24h"] <= h["7d"] <= h["30d"]


def test_volta_ao_valor_original():
    assert math.isclose(horizontes(0.12)["30d"], 0.12, rel_tol=1e-12)


def test_valores_conhecidos():
    lam = lambda_de(0.12, 30)
    assert math.isclose(prob_em(lam, 7), 1 - (1 - 0.12) ** (7 / 30), rel_tol=1e-12)


def test_entradas_invalidas():
    with pytest.raises(ValueError):
        lambda_de(1.0, 30)
    with pytest.raises(ValueError):
        lambda_de(0.1, 0)
    with pytest.raises(ValueError):
        prob_em(-0.1, 7)
