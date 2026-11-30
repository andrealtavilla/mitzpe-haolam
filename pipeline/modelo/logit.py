"""Regressão logística com offset e penalização L2, em NumPy puro.

    logit(P30) = logit(prior30) + b + Σ wᵢ·xᵢ

O offset é o prior (taxa-base): os sinais só deslocam o log-odds a partir
dele. A penalização L2 puxa os pesos para zero, o que é essencial aqui:
há pouquíssimos eventos reais e sem isso o modelo decoraria o ruído.
"""
import numpy as np


def logit(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def sig(x):
    return 1 / (1 + np.exp(-x))


def ajustar(X, y, offset, l2=10.0, iteracoes=200):
    """Newton-Raphson (IRLS). Devolve (b, w). Valores ausentes viram 0 (= normal)."""
    X = np.nan_to_num(X, nan=0.0)
    n, k = X.shape
    A = np.hstack([np.ones((n, 1)), X])
    beta = np.zeros(k + 1)
    pen = np.full(k + 1, l2)
    # o intercepto também é penalizado: ele é comum às 3 frentes e, solto,
    # tenta corrigir o prior de uma frente às custas das outras
    for _ in range(iteracoes):
        p = sig(offset + A @ beta)
        g = A.T @ (y - p) - pen * beta
        W = p * (1 - p)
        H = (A * W[:, None]).T @ A + np.diag(pen)
        passo = np.clip(np.linalg.solve(H, g), -1.0, 1.0)  # passos curtos evitam divergência
        beta += passo
        if np.max(np.abs(passo)) < 1e-8:
            break
    return beta[0], beta[1:]


def prever(X, offset, b, w):
    X = np.nan_to_num(X, nan=0.0)
    return sig(offset + b + X @ w)


def contribuicoes(x, w):
    """Quanto cada feature desloca o log-odds hoje."""
    return np.nan_to_num(x, nan=0.0) * w


def covariancia(X, offset, b, w, l2):
    """Covariância aproximada dos coeficientes (inversa da Hessiana penalizada, aproximação de Laplace).

    Serve para a margem de incerteza: mostra o quanto o número mudaria
    com outros pesos igualmente plausíveis dados os poucos eventos reais.
    """
    X = np.nan_to_num(X, nan=0.0)
    A = np.hstack([np.ones((X.shape[0], 1)), X])
    beta = np.concatenate([[b], w])
    p = sig(offset + A @ beta)
    H = (A * (p * (1 - p))[:, None]).T @ A + np.diag(np.full(len(beta), l2))
    return np.linalg.inv(H)
