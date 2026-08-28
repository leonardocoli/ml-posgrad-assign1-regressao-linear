"""Secao 7 (item 2) -- versão vetorizada de custo e gradiente.

Mesma matemática de src/regressao.py, mas os somatórios viram produtos internos
NumPy: um único laço em C, sem overhead de bytecode por elemento.
"""

from __future__ import annotations

import numpy as np


def _erros(theta, xs: np.ndarray, ys: np.ndarray) -> np.ndarray:
    """h_theta(x) - y para todos os exemplos de uma vez."""
    return theta[0] + theta[1] * xs - ys


def J_vec(theta, xs: np.ndarray, ys: np.ndarray) -> float:
    """J(theta) = (1/2m) * sum(erro^2)  -- eq. 7 do enunciado."""
    e = _erros(theta, xs, ys)
    return float(e @ e) / (2 * len(xs))


def gradient_vec(i: int, theta, xs: np.ndarray, ys: np.ndarray) -> float:
    """dJ/dtheta_i = (1/m) * sum(erro * x_i), com x_0 = 1 e x_1 = x."""
    e = _erros(theta, xs, ys)
    if i == 0:
        return float(e.sum()) / len(xs)
    if i == 1:
        return float(e @ xs) / len(xs)
    raise IndexError(f"modelo univariado tem apenas theta[0] e theta[1]; recebi i={i}")


def custo_e_gradiente_vec(theta, xs: np.ndarray, ys: np.ndarray) -> tuple[float, float, float]:
    """(J, dJ/dtheta0, dJ/dtheta1) numa única passada -- usado no laço de treino."""
    e = _erros(theta, xs, ys)
    m = len(xs)
    return float(e @ e) / (2 * m), float(e.sum()) / m, float(e @ xs) / m
