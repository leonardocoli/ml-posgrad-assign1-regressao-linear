"""Gradient checking: a derivada analítica bate com a diferença finita?

Se este teste falhar, todo o resto do exercício está errado -- o treinamento
convergiria para o lugar errado sem dar nenhum sinal de erro.
"""

from __future__ import annotations

import numpy as np
import pytest

from src.dataset import gerar_base
from src.regressao import J, custo_e_gradiente, gradient, h


@pytest.fixture(scope="module")
def base():
    xs, ys, *_ = gerar_base()
    return xs, ys


@pytest.mark.parametrize("theta", [(0.0, 0.0), (1.6, 0.8), (-2.5, 3.1), (10.0, -7.0)])
@pytest.mark.parametrize("i", [0, 1])
def test_gradiente_bate_com_diferenca_finita(base, theta, i):
    xs, ys = base
    delta = 1e-6

    theta_mais = list(theta); theta_mais[i] += delta
    theta_menos = list(theta); theta_menos[i] -= delta
    # Diferença central: erro O(delta^2), bem melhor que a diferença à frente.
    numerico = (J(theta_mais, xs, ys) - J(theta_menos, xs, ys)) / (2 * delta)

    assert gradient(i, theta, xs, ys) == pytest.approx(numerico, rel=1e-6, abs=1e-8)


def test_gradiente_zero_no_otimo(base):
    """No mínimo o gradiente é nulo -- é isso que faz o GD parar de andar."""
    from src.analitico import equacao_normal

    xs, ys = base
    theta_otimo = equacao_normal(xs, ys)
    assert gradient(0, theta_otimo, xs, ys) == pytest.approx(0.0, abs=1e-12)
    assert gradient(1, theta_otimo, xs, ys) == pytest.approx(0.0, abs=1e-12)


def test_custo_e_gradiente_bate_com_as_funcoes_separadas(base):
    xs, ys = base
    theta = (0.3, -1.2)
    custo, g0, g1 = custo_e_gradiente(theta, xs, ys)
    assert custo == pytest.approx(J(theta, xs, ys), rel=1e-12)
    assert g0 == pytest.approx(gradient(0, theta, xs, ys), rel=1e-12)
    assert g1 == pytest.approx(gradient(1, theta, xs, ys), rel=1e-12)


def test_custo_nao_negativo_e_minimo_no_otimo(base):
    from src.analitico import equacao_normal

    xs, ys = base
    theta_otimo = equacao_normal(xs, ys)
    j_otimo = J(theta_otimo, xs, ys)
    assert j_otimo >= 0.0
    for perturbacao in [(0.1, 0.0), (0.0, 0.1), (-0.05, 0.05)]:
        vizinho = (theta_otimo[0] + perturbacao[0], theta_otimo[1] + perturbacao[1])
        assert J(vizinho, xs, ys) > j_otimo


def test_h_aceita_escalar_e_array():
    theta = (1.5, -2.0)
    assert h(2.0, theta) == pytest.approx(1.5 - 4.0)
    np.testing.assert_allclose(h(np.array([0.0, 1.0]), theta), [1.5, -0.5])


def test_gradient_rejeita_indice_invalido(base):
    """Modelo univariado: só existem theta[0] e theta[1]."""
    from src.vetorizado import gradient_vec

    xs, ys = base
    with pytest.raises(IndexError):
        gradient_vec(2, (0.0, 0.0), xs, ys)
