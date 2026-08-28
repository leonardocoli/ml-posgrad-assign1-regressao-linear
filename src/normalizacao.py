"""Secao 5.4 -- normalização (feature scaling) e volta ao espaço original."""

from __future__ import annotations

import numpy as np


def normalizar(xs: np.ndarray) -> tuple[np.ndarray, float, float]:
    """x_norm = (x - média) / desvio.  Retorna (x_norm, média, desvio).

    Usa desvio populacional (ddof=0), como nos slides: média zero, variância 1.
    """
    xs = np.asarray(xs, dtype=float)
    mu = float(xs.mean())
    s = float(xs.std())
    if s == 0.0:
        raise ValueError("desvio-padrão zero: x é constante, não dá para normalizar")
    return (xs - mu) / s, mu, s


def desnormalizar_theta(theta_norm, mu: float, s: float) -> tuple[float, float]:
    """Converte theta aprendido no espaço normalizado para o espaço original.

    t0 + t1*(x - mu)/s  =  (t0 - t1*mu/s) + (t1/s)*x
    Sem isso, comparar theta com os verdadeiros a e b não faz sentido.
    """
    t0, t1 = float(theta_norm[0]), float(theta_norm[1])
    return t0 - t1 * mu / s, t1 / s


def normalizar_theta(theta, mu: float, s: float) -> tuple[float, float]:
    """Operação inversa da anterior (usada nos testes)."""
    t0, t1 = float(theta[0]), float(theta[1])
    return t0 + t1 * mu, t1 * s
