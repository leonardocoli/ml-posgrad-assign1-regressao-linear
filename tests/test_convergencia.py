"""O treinamento chega mesmo no mínimo? E os limites teóricos se confirmam?"""

from __future__ import annotations

import numpy as np
import pytest

import config
from src.analitico import (custo_minimo_esperado, diagnostico_convergencia,
                           equacao_normal)
from src.dataset import gerar_base
from src.normalizacao import desnormalizar_theta, normalizar, normalizar_theta
from src.regressao import J, train_gradient_descent


@pytest.fixture(scope="module")
def base():
    xs, ys, *_ = gerar_base()
    return xs, ys


def test_gd_converge_para_a_equacao_normal(base):
    """Dois métodos independentes têm de dar a mesma resposta."""
    xs, ys = base
    r = train_gradient_descent((0.0, 0.0), xs, ys, alpha=0.1,
                               max_epochs=20_000, backend="vetorizado")
    assert r.theta == pytest.approx(equacao_normal(xs, ys), abs=1e-8)


def test_custo_decresce_monotonicamente_quando_alpha_e_estavel(base):
    """alpha < alpha_critico garante descida a cada época."""
    xs, ys = base
    r = train_gradient_descent((0.0, 0.0), xs, ys, alpha=0.1,
                               max_epochs=500, backend="vetorizado")
    diffs = np.diff(r.historico_custo)
    assert (diffs <= 1e-15).all()


def test_alpha_acima_do_critico_diverge(base):
    """0.9 > 2/lambda_max ~= 0.653 -> tem de explodir. Base do Experimento 2."""
    xs, ys = base
    diag = diagnostico_convergencia(xs)
    assert diag["alpha_critico"] == pytest.approx(0.653, abs=0.01)

    r = train_gradient_descent((0.0, 0.0), xs, ys, alpha=0.9,
                               max_epochs=config.MAX_EPOCAS, backend="vetorizado")
    assert r.divergiu


def test_normalizacao_deixa_a_hessiana_identidade(base):
    """kappa cai de ~3.06 para 1.0 e alpha_critico sobe de ~0.65 para 2.0."""
    xs, _ = base
    x_norm, _, _ = normalizar(xs)
    assert diagnostico_convergencia(xs)["kappa"] == pytest.approx(3.06, abs=0.02)
    assert diagnostico_convergencia(x_norm)["kappa"] == pytest.approx(1.0, abs=1e-9)
    assert diagnostico_convergencia(x_norm)["alpha_critico"] == pytest.approx(2.0, abs=1e-9)


def test_alpha_09_passa_a_convergir_apos_normalizar(base):
    """A taxa que divergia vira a melhor de todas. Coração do Experimento 4."""
    xs, ys = base
    x_norm, mu, s = normalizar(xs)
    r = train_gradient_descent((0.0, 0.0), x_norm, ys, alpha=0.9,
                               max_epochs=1000, backend="vetorizado")
    assert not r.divergiu
    assert desnormalizar_theta(r.theta, mu, s) == pytest.approx(equacao_normal(xs, ys), abs=1e-6)


def test_desnormalizacao_e_inversa_da_normalizacao(base):
    xs, _ = base
    _, mu, s = normalizar(xs)
    theta = (1.23, -4.56)
    assert normalizar_theta(desnormalizar_theta(theta, mu, s), mu, s) == pytest.approx(theta)


def test_custo_minimo_bate_com_a_previsao_do_ruido(base):
    """J* ~= sigma^2/2: o piso que o ruído impõe. Explica o custo nunca zerar."""
    xs, ys = base
    j_otimo = J(equacao_normal(xs, ys), xs, ys)
    previsto = custo_minimo_esperado(config.SIGMA, len(xs))
    assert j_otimo == pytest.approx(previsto, rel=0.30)
    assert j_otimo > 0.0


def test_criterio_de_parada_para_antes_do_teto(base):
    """epsilon menor exige mais épocas."""
    xs, ys = base
    r6 = train_gradient_descent((0.0, 0.0), xs, ys, alpha=0.1,
                                max_epochs=200_000, epsilon=1e-6, backend="vetorizado")
    r8 = train_gradient_descent((0.0, 0.0), xs, ys, alpha=0.1,
                                max_epochs=200_000, epsilon=1e-8, backend="vetorizado")
    assert r6.parou_por_epsilon and r8.parou_por_epsilon
    assert r6.epocas_executadas < r8.epocas_executadas


def test_sinal_invertido_diverge(base):
    """Secao 6: '+' faz ascensão do gradiente, maximizando o custo."""
    xs, ys = base
    errado = train_gradient_descent((0.0, 0.0), xs, ys, alpha=0.01,
                                    max_epochs=2000, backend="vetorizado",
                                    descendente=False)
    assert errado.historico_custo[10] > errado.historico_custo[0]


def test_ponto_de_partida_nao_muda_o_otimo(base):
    """J é convexa: qualquer inicialização leva ao mesmo mínimo global."""
    xs, ys = base
    otimo = equacao_normal(xs, ys)
    for inicio in [(0.0, 0.0), (10.0, -10.0), (-5.0, 5.0)]:
        r = train_gradient_descent(inicio, xs, ys, alpha=0.1,
                                   max_epochs=20_000, backend="vetorizado")
        assert r.theta == pytest.approx(otimo, abs=1e-8)
