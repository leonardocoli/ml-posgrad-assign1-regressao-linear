"""Secao 4 -- implementação obrigatória. Assinaturas idênticas às do enunciado.

Esta é a versão de referência: somatórios com laço `for` explícito, como pede a
secao 7 (item 1). A versão vetorizada está em src/vetorizado.py.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from src.vetorizado import custo_e_gradiente_vec


# --------------------------------------------------------------------------- #
# 1. Hipótese
# --------------------------------------------------------------------------- #
def h(x, theta):
    """Hipótese linear h_theta(x) = theta0 + theta1*x  (eq. 1). Aceita escalar ou array."""
    return theta[0] + theta[1] * x


# --------------------------------------------------------------------------- #
# 2. Função de custo
# --------------------------------------------------------------------------- #
def J(theta, xs, ys):
    """Custo quadrático médio (eq. 7): J = (1/2m) * sum_i (h(x_i) - y_i)^2.

    O 1/2 não é estatística, é conveniência: ele cancela o 2 que desce do
    expoente quando derivamos.
    """
    m = len(xs)
    soma = 0.0
    for k in range(m):
        erro = h(xs[k], theta) - ys[k]
        soma += erro * erro
    return soma / (2.0 * m)


# --------------------------------------------------------------------------- #
# 3. Gradiente
# --------------------------------------------------------------------------- #
def gradient(i, theta, xs, ys):
    """Derivada parcial dJ/dtheta[i].

    Regra da cadeia sobre a eq. 7 dá  dJ/dtheta_i = (1/m) * sum_k (h(x_k) - y_k) * x_i^(k).
    A fórmula é a mesma para theta0 e theta1; muda só o fator que sobra:
    x_0 = 1 (o termo constante) e x_1 = x.
    """
    m = len(xs)
    soma = 0.0
    for k in range(m):
        erro = h(xs[k], theta) - ys[k]
        x_i = 1.0 if i == 0 else xs[k]   # x_0 = 1 por convenção; x_1 = x
        soma += erro * x_i
    return soma / m


def custo_e_gradiente(theta, xs, ys):
    """(J, dJ/dtheta0, dJ/dtheta1) numa única varredura -- 3x menos trabalho que
    chamar J + gradient(0) + gradient(1) separadamente."""
    m = len(xs)
    s_custo = s_g0 = s_g1 = 0.0
    for k in range(m):
        erro = h(xs[k], theta) - ys[k]
        s_custo += erro * erro
        s_g0 += erro
        s_g1 += erro * xs[k]
    return s_custo / (2.0 * m), s_g0 / m, s_g1 / m


# --------------------------------------------------------------------------- #
# 4. Treinamento
# --------------------------------------------------------------------------- #
@dataclass
class Treino:
    """Resultado de um treinamento. historico_custo[k] = J(theta após k épocas)."""

    theta: tuple[float, float]
    historico_custo: list[float]
    snapshots: dict[int, tuple[float, float]] = field(default_factory=dict)
    epocas_executadas: int = 0
    parou_por_epsilon: bool = False
    divergiu: bool = False
    alpha: float = 0.0

    @property
    def custo_final(self) -> float:
        return self.historico_custo[-1]


def train_gradient_descent(
    theta0,
    xs,
    ys,
    alpha,
    max_epochs,
    epsilon=None,
    *,
    backend="laco",
    epocas_snapshot=(),
    descendente=True,
):
    """Descenso do gradiente em lote (batch): cada época varre todos os m exemplos.

    Parâmetros extras (todos opcionais, a assinatura do enunciado é preservada):
      backend        -- "laco" (referência) ou "vetorizado" (mesmo algoritmo, somatórios NumPy)
      epocas_snapshot-- épocas em que guardar uma cópia de theta (Exp. 1)
      descendente    -- False inverte o sinal do passo, para demonstrar a secao 6
    """
    passo_fn = custo_e_gradiente if backend == "laco" else custo_e_gradiente_vec
    xs = np.asarray(xs, dtype=float)
    ys = np.asarray(ys, dtype=float)

    theta = (float(theta0[0]), float(theta0[1]))
    sinal = -1.0 if descendente else +1.0   # secao 6: o correto é MENOS

    historico: list[float] = []
    snapshots: dict[int, tuple[float, float]] = {}
    if 0 in epocas_snapshot:
        snapshots[0] = theta

    epoca = 0
    parou_por_epsilon = False
    divergiu = False

    # alpha grande faz o custo estourar para inf/nan; queremos registrar isso
    # como resultado do experimento, não como warning no terminal.
    with np.errstate(over="ignore", invalid="ignore"):
        while True:
            custo, g0, g1 = passo_fn(theta, xs, ys)
            historico.append(custo)

            if not np.isfinite(custo):
                divergiu = True
                break
            if epoca >= max_epochs:
                break
            if epsilon is not None and epoca >= 1:
                if abs(historico[-1] - historico[-2]) < epsilon:
                    parou_por_epsilon = True
                    break

            # Atualização SIMULTÂNEA: g0 e g1 foram medidos no mesmo theta.
            # Escrever theta[0] antes de calcular g1 daria um gradiente errado.
            theta = (theta[0] + sinal * alpha * g0,
                     theta[1] + sinal * alpha * g1)
            epoca += 1
            if epoca in epocas_snapshot:
                snapshots[epoca] = theta

    return Treino(
        theta=theta,
        historico_custo=historico,
        snapshots=snapshots,
        epocas_executadas=epoca,
        parou_por_epsilon=parou_por_epsilon,
        divergiu=divergiu,
        alpha=alpha,
    )


# --------------------------------------------------------------------------- #
# 5. Visualização
# --------------------------------------------------------------------------- #
def print_modelo(theta, xs, ys, a, b, *, ax=None, titulo=None):
    """Plota os dados, a reta verdadeira f_true(x) = a + b*x e a reta aprendida."""
    import matplotlib.pyplot as plt

    if ax is None:
        _, ax = plt.subplots(figsize=(7, 4.5))

    grade = np.linspace(float(np.min(xs)), float(np.max(xs)), 200)
    ax.scatter(xs, ys, s=18, alpha=0.55, color="#4C72B0", label="dados $(x^{(i)}, y^{(i)})$")
    ax.plot(grade, a + b * grade, lw=2.2, color="#111111", ls="--",
            label=f"verdadeira: ${a:.3f} {b:+.3f}x$")
    ax.plot(grade, h(grade, theta), lw=2.2, color="#C44E52",
            label=rf"aprendida: ${theta[0]:.3f} {theta[1]:+.3f}x$")

    ax.set_xlabel("$x$")
    ax.set_ylabel("$y$")
    ax.set_title(titulo or "Modelo aprendido vs. função verdadeira")
    ax.legend(loc="best", fontsize=9)
    ax.grid(alpha=0.25)
    return ax
