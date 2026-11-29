import numpy as np

from pipeline.modelo.logit import ajustar, logit, prever


def test_recupera_sinal_informativo():
    rng = np.random.default_rng(0)
    n = 20000
    x = rng.normal(size=(n, 2))
    off = np.full(n, logit(0.02))
    p = 1 / (1 + np.exp(-(off + 1.2 * x[:, 0])))
    y = (rng.random(n) < p).astype(float)
    b, w = ajustar(x, y, off, l2=1.0)
    assert w[0] > 0.8 and abs(w[1]) < 0.2


def test_sem_eventos_fica_perto_do_prior():
    rng = np.random.default_rng(1)
    x = rng.normal(size=(5000, 3))
    off = np.full(5000, logit(0.01))
    b, w = ajustar(x, np.zeros(5000), off, l2=10.0)
    assert np.all(np.abs(w) < 0.3)


def test_valores_ausentes_valem_zero():
    p = prever(np.array([[np.nan, np.nan]]), np.array([logit(0.05)]), 0.0, np.array([1.0, 1.0]))
    assert abs(p[0] - 0.05) < 1e-6
