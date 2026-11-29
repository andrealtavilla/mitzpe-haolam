"""Conversão coerente entre horizontes.

A probabilidade vira uma taxa de risco diária λ (processo de Poisson):
    P(t) = 1 - exp(-λ·t)
Assim P(24h) <= P(7d) <= P(30d) sempre, para qualquer λ >= 0.
"""
import math


def lambda_de(p, dias):
    """Taxa diária λ a partir da probabilidade p em um horizonte de `dias`."""
    if not 0 <= p < 1:
        raise ValueError("p deve estar em [0, 1)")
    if dias <= 0:
        raise ValueError("dias deve ser positivo")
    return -math.log(1 - p) / dias


def prob_em(lam, dias):
    """Probabilidade de o evento ocorrer em até `dias`, dada a taxa λ."""
    if lam < 0:
        raise ValueError("λ não pode ser negativo")
    return 1 - math.exp(-lam * dias)


def horizontes(p30):
    """Devolve as probabilidades em 1, 7 e 30 dias a partir da de 30 dias."""
    lam = lambda_de(p30, 30)
    return {"24h": prob_em(lam, 1), "7d": prob_em(lam, 7), "30d": prob_em(lam, 30), "lambda": lam}
