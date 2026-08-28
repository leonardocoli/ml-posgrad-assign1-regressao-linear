"""Experimento 3 (secao 5.3) -- estimados vs. verdadeiros.

A tabela pedida pelo enunciado, mais a régua que permite responder "as
diferenças são compatíveis com o ruído?": o erro padrão teórico de cada
parâmetro.
"""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Ellipse

import config
from src import io_utils, viz
from src.analitico import equacao_normal, erros_padrao
from src.dataset import gerar_base
from src.regressao import J, train_gradient_descent

ALPHA = 0.1
EPOCAS = 20_000  # bem além do necessário: aqui queremos theta convergido, não velocidade


def executar() -> dict:
    xs, ys, a, b, sigma = gerar_base()

    treino = train_gradient_descent(config.THETA_INICIAL, xs, ys, alpha=ALPHA,
                                    max_epochs=EPOCAS, backend="vetorizado")
    theta0, theta1 = treino.theta
    theta_normal = equacao_normal(xs, ys)   # verificação independente
    se = erros_padrao(xs, sigma)

    erro0, erro1 = abs(a - theta0), abs(b - theta1)

    # --- Tabela pedida no enunciado -----------------------------------------
    io_utils.emitir(
        "exp3_parametros",
        "Experimento 3 — parâmetros verdadeiros vs. estimados",
        ["Parâmetro", "Valor verdadeiro", "Valor estimado", "Erro absoluto"],
        [["Intercepto (theta_0)", a, theta0, erro0],
         ["Inclinação (theta_1)", b, theta1, erro1]],
    )

    # --- Tabela de diagnóstico: o erro é compatível com o ruído? ------------
    io_utils.emitir(
        "exp3_diagnostico_ruido",
        "Experimento 3 — o erro é explicado pelo ruído?",
        ["Parâmetro", "Erro absoluto", "Erro padrão teórico", "Erro / EP",
         "Dentro de 2 EP?"],
        [["theta_0", erro0, se["se_theta0"], erro0 / se["se_theta0"],
          "sim" if erro0 <= 2 * se["se_theta0"] else "não"],
         ["theta_1", erro1, se["se_theta1"], erro1 / se["se_theta1"],
          "sim" if erro1 <= 2 * se["se_theta1"] else "não"]],
    )

    # --- Tabela de verificação: GD vs equação normal -------------------------
    io_utils.emitir(
        "exp3_verificacao_equacao_normal",
        "Experimento 3 — descenso do gradiente vs. equação normal (verificação)",
        ["Parâmetro", "GD (iterativo)", "Equação normal (exato)", "Diferença"],
        [["theta_0", theta0, theta_normal[0], abs(theta0 - theta_normal[0])],
         ["theta_1", theta1, theta_normal[1], abs(theta1 - theta_normal[1])]],
    )

    # --- Figura: onde theta caiu, em relação ao ruído esperado --------------
    fig, ax = plt.subplots(figsize=(6.4, 5.2))
    # Maior primeiro, senão a elipse de 2 EP cobre a de 1 EP.
    for k, cor, z in [(2, "#EFEFEF", 1), (1, "#DDDDDD", 2)]:
        ax.add_patch(Ellipse(
            (a, b), 2 * k * se["se_theta0"], 2 * k * se["se_theta1"],
            facecolor=cor, edgecolor="none", zorder=z,
            label=f"{k} erro padrão" if k == 1 else f"{k} erros padrão"))
    ax.scatter([a], [b], marker="*", s=260, color=viz.COR_VERDADEIRA, zorder=4,
               label=f"verdadeiro (a={a:.2f}, b={b:.2f})")
    ax.scatter([theta0], [theta1], marker="o", s=110, color=viz.COR_APRENDIDA, zorder=5,
               label=rf"estimado ($\theta_0$={theta0:.3f}, $\theta_1$={theta1:.3f})")
    ax.set_xlabel(r"$\theta_0$ (intercepto)"); ax.set_ylabel(r"$\theta_1$ (inclinação)")
    ax.set_title("Exp. 3 — estimativa dentro da incerteza imposta pelo ruído")
    # Fora dos eixos: a legenda sobrepunha exatamente o marcador do centro.
    ax.legend(fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.13), ncol=2)
    viz.salvar(fig, "exp3_estimado_vs_verdadeiro")

    resultado = {
        "alpha": ALPHA, "epocas": EPOCAS,
        "a_true": a, "b_true": b, "sigma": sigma,
        "theta0_estimado": theta0, "theta1_estimado": theta1,
        "erro_absoluto_theta0": erro0, "erro_absoluto_theta1": erro1,
        "se_theta0_teorico": se["se_theta0"], "se_theta1_teorico": se["se_theta1"],
        "erro_em_unidades_de_se": [erro0 / se["se_theta0"], erro1 / se["se_theta1"]],
        "theta_equacao_normal": list(theta_normal),
        "diferenca_gd_vs_equacao_normal": [abs(theta0 - theta_normal[0]),
                                           abs(theta1 - theta_normal[1])],
        "custo_final": J(treino.theta, xs, ys),
    }
    io_utils.registrar("exp3_parametros", resultado)
    return resultado
