"""A base individual está correta e é reprodutível?"""

from __future__ import annotations

import numpy as np
import pytest

import config
from src.dataset import gerar_base


def test_parametros_da_matricula():
    """d1=3, d2=6 -> a=1.6, b=0.8, sigma=0.65, seed=1036 (eqs. 2-4)."""
    _, _, a, b, sigma = gerar_base()
    assert a == pytest.approx(1.6)
    assert b == pytest.approx(0.8)
    assert sigma == pytest.approx(0.65)
    assert config.SEED == 1036


def test_malha_de_entrada():
    xs, ys, *_ = gerar_base()
    assert len(xs) == 100 and len(ys) == 100
    assert xs[0] == pytest.approx(-3.0) and xs[-1] == pytest.approx(3.0)
    np.testing.assert_allclose(np.diff(xs), np.diff(xs)[0])  # uniformemente espaçados


def test_reprodutibilidade():
    """Mesma seed, mesma base -- requisito de entrega."""
    xs1, ys1, *_ = gerar_base()
    xs2, ys2, *_ = gerar_base()
    np.testing.assert_array_equal(xs1, xs2)
    np.testing.assert_array_equal(ys1, ys2)


def test_matriculas_diferentes_geram_bases_diferentes():
    _, ys_meu, *_ = gerar_base()
    _, ys_outro, *_ = gerar_base(d1=0, d2=0)
    assert not np.allclose(ys_meu, ys_outro)


def test_ruido_tem_a_escala_esperada():
    """Resíduos em torno da reta verdadeira devem ter desvio ~ sigma."""
    xs, ys, a, b, sigma = gerar_base()
    residuos = ys - (a + b * xs)
    assert residuos.std() == pytest.approx(sigma, rel=0.20)
    assert abs(residuos.mean()) < 3 * sigma / np.sqrt(len(xs))
