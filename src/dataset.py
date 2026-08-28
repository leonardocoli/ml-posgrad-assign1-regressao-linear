"""Secao 3 -- geração da base de dados individual."""

from __future__ import annotations

import numpy as np

import config


def gerar_base(
    d1: int = None,
    d2: int = None,
    n: int = None,
    x_min: float = None,
    x_max: float = None,
) -> tuple[np.ndarray, np.ndarray, float, float, float]:
    """Gera (xs, ys, a, b, sigma) exatamente como o Listing 1 do enunciado.

    y = a + b*x + ruído,  ruído ~ N(0, sigma^2).
    A seed depende de d1/d2, então cada matrícula produz uma base diferente.
    """
    d1 = config.D1 if d1 is None else d1
    d2 = config.D2 if d2 is None else d2
    n = config.N_PONTOS if n is None else n
    x_min = config.X_MIN if x_min is None else x_min
    x_max = config.X_MAX if x_max is None else x_max

    a = 1.0 + 0.2 * d1
    b = -1.0 + 0.3 * d2
    sigma = 0.2 + 0.05 * (d1 + d2)

    # RandomState (API legada) reproduz o np.random.seed/randn do enunciado,
    # sem tocar no estado global do processo.
    rng = np.random.RandomState(1000 + 10 * d1 + d2)

    xs = np.linspace(x_min, x_max, n)
    ys = a + b * xs + rng.randn(len(xs)) * sigma
    return xs, ys, a, b, sigma


def gerar_base_sintetica(n: int, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """Base maior, só para o benchmark da secao 7 (não é a base avaliada)."""
    rng = np.random.RandomState(seed)
    xs = np.linspace(config.X_MIN, config.X_MAX, n)
    ys = config.A_TRUE + config.B_TRUE * xs + rng.randn(n) * config.SIGMA
    return xs, ys
