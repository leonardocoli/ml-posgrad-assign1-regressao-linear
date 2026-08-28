"""Laço e vetorizado precisam ser a MESMA função, só que com performances diferentes."""

from __future__ import annotations

import numpy as np
import pytest

from src.dataset import gerar_base
from src.regressao import J, custo_e_gradiente, gradient, train_gradient_descent
from src.vetorizado import J_vec, custo_e_gradiente_vec, gradient_vec


@pytest.fixture(scope="module")
def base():
    xs, ys, *_ = gerar_base()
    return xs, ys


@pytest.mark.parametrize("theta", [(0.0, 0.0), (1.6, 0.8), (-4.0, 2.5)])
def test_custo_identico(base, theta):
    xs, ys = base
    assert J(theta, xs, ys) == pytest.approx(J_vec(theta, xs, ys), rel=1e-12)


@pytest.mark.parametrize("i", [0, 1])
def test_gradiente_identico(base, i):
    xs, ys = base
    theta = (0.7, -1.3)
    assert gradient(i, theta, xs, ys) == pytest.approx(gradient_vec(i, theta, xs, ys), rel=1e-12)


def test_custo_e_gradiente_identicos(base):
    xs, ys = base
    theta = (0.7, -1.3)
    for lento, rapido in zip(custo_e_gradiente(theta, xs, ys),
                             custo_e_gradiente_vec(theta, xs, ys)):
        assert lento == pytest.approx(rapido, rel=1e-12)


def test_trajetorias_de_treino_coincidem(base):
    """Os experimentos usam o backend rápido; isto garante que é o mesmo algoritmo."""
    xs, ys = base
    kwargs = dict(theta0=(0.0, 0.0), xs=xs, ys=ys, alpha=0.1, max_epochs=300)
    lento = train_gradient_descent(**kwargs, backend="laco")
    rapido = train_gradient_descent(**kwargs, backend="vetorizado")

    assert lento.theta == pytest.approx(rapido.theta, rel=1e-10)
    np.testing.assert_allclose(lento.historico_custo, rapido.historico_custo, rtol=1e-10)
