"""Referências analíticas usadas para VERIFICAR o descenso do gradiente.

Nada aqui treina o modelo entregue -- é tudo conferência independente. A
proibição do enunciado é usar regressão pronta (LinearRegression) no treinamento
principal; a equação normal aparece nos próprios slides como alternativa ao GD e
está implementada à mão abaixo.
"""

from __future__ import annotations

import numpy as np


def matriz_design(xs: np.ndarray) -> np.ndarray:
    """X = [1, x] -- a coluna de 1s é o x_0 que multiplica theta_0."""
    xs = np.asarray(xs, dtype=float)
    return np.column_stack([np.ones_like(xs), xs])


def equacao_normal(xs, ys) -> tuple[float, float]:
    """theta = (X^T X)^-1 X^T y -- solução exata de mínimos quadrados, sem iteração."""
    X = matriz_design(xs)
    y = np.asarray(ys, dtype=float)
    theta = np.linalg.solve(X.T @ X, X.T @ y)   # solve é mais estável que inv()
    return float(theta[0]), float(theta[1])


def hessiana(xs) -> np.ndarray:
    """H = (1/m) X^T X. Para J quadrática, a Hessiana é constante (não depende de theta)."""
    X = matriz_design(xs)
    return (X.T @ X) / len(X)


def diagnostico_convergencia(xs) -> dict:
    """Limites teóricos do descenso do gradiente para esta base.

    GD com passo fixo converge sse alpha < 2/lambda_max. A velocidade é
    governada pelo número de condição kappa = lambda_max/lambda_min: kappa = 1
    significa curvas de nível circulares e convergência em ~1 passo.
    """
    H = hessiana(xs)
    autovalores = np.linalg.eigvalsh(H)
    lmin, lmax = float(autovalores[0]), float(autovalores[-1])
    return {
        "hessiana": H.tolist(),
        "lambda_min": lmin,
        "lambda_max": lmax,
        "alpha_critico": 2.0 / lmax,
        "kappa": lmax / lmin,
        "alpha_otimo": 2.0 / (lmax + lmin),
    }


def erros_padrao(xs, sigma: float) -> dict:
    """Erro padrão teórico de theta0 e theta1 (mínimos quadrados com ruído N(0, sigma^2)).

    Serve de régua para o Experimento 3: se |a - theta0| for da ordem de 1-2
    erros padrão, a diferença é explicada pelo ruído, não por falha do treino.
    """
    xs = np.asarray(xs, dtype=float)
    m = len(xs)
    x_bar = float(xs.mean())
    sxx = float(((xs - x_bar) ** 2).sum())
    return {
        "se_theta0": sigma * np.sqrt(1.0 / m + x_bar**2 / sxx),
        "se_theta1": sigma / np.sqrt(sxx),
        "sxx": sxx,
        "x_bar": x_bar,
    }


def custo_minimo_esperado(sigma: float, m: int) -> float:
    """E[J*] = (sigma^2/2) * (1 - 2/m).

    O ruído é irredutível: mesmo com theta perfeito, sobra sigma^2/2. Os 2 graus
    de liberdade gastos ao estimar theta0 e theta1 reduzem isso levemente.
    Este é o número que explica "por que o custo não chega a zero".
    """
    return (sigma**2 / 2.0) * (1.0 - 2.0 / m)


def desvio_custo_minimo(sigma: float, m: int) -> float:
    """Desvio-padrão de J* entre realizações da base.

    RSS/sigma^2 segue uma qui-quadrado com m-2 graus de liberdade, cuja variância
    é 2(m-2). Como J* = RSS/(2m):  sd(J*) = (sigma^2/2m) * sqrt(2(m-2)).

    Serve para responder "meu J* deu 0.244 e a teoria previa 0.207, está errado?"
    com um número em vez de um encolher de ombros: basta ver a quantos desvios
    isso corresponde.
    """
    return (sigma**2 / (2.0 * m)) * np.sqrt(2.0 * (m - 2))
