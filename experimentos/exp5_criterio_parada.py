"""Experimento 5 (secao 5.5) -- critério de parada |J_t - J_{t-1}| < epsilon.

Ponto conceitual: esse critério mede *progresso por época*, não *distância até o
ótimo*. Como o progresso é proporcional a alpha, um alpha pequeno pode disparar
a parada cedo demais, ainda longe do mínimo.
"""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np

import config
from src import io_utils, viz
from src.analitico import equacao_normal
from src.dataset import gerar_base
from src.regressao import J, train_gradient_descent

ALPHAS = (0.1, 0.01, 0.001)


def executar() -> dict:
    xs, ys, a, b, _ = gerar_base()
    theta_otimo = equacao_normal(xs, ys)
    j_otimo = J(theta_otimo, xs, ys)

    linhas, detalhes = [], {}
    treinos = {}
    for alpha in ALPHAS:
        for eps in config.EPSILONS:
            tr = train_gradient_descent(
                config.THETA_INICIAL, xs, ys, alpha=alpha,
                max_epochs=config.MAX_EPOCAS_CRITERIO_PARADA,
                epsilon=eps, backend="vetorizado",
            )
            treinos[(alpha, eps)] = tr
            # Distância até o ótimo verdadeiro: mostra se a parada foi prematura.
            dist = float(np.hypot(tr.theta[0] - theta_otimo[0], tr.theta[1] - theta_otimo[1]))
            linhas.append([
                f"{alpha:g}", f"{eps:.0e}",
                tr.epocas_executadas,
                "epsilon" if tr.parou_por_epsilon else "max_epochs",
                tr.custo_final, tr.custo_final - j_otimo, dist,
            ])
            detalhes[f"alpha={alpha:g}|eps={eps:.0e}"] = {
                "epocas": tr.epocas_executadas,
                "parou_por_epsilon": tr.parou_por_epsilon,
                "custo_final": tr.custo_final,
                "excesso_sobre_J_otimo": tr.custo_final - j_otimo,
                "distancia_ate_theta_otimo": dist,
                "theta_final": list(tr.theta),
            }

    io_utils.emitir(
        "exp5_criterio_parada",
        "Experimento 5 — épocas necessárias por critério de parada",
        ["alpha", "epsilon", "Épocas", "Parou por", "J final",
         "J final - J*", "Distância até theta*"],
        linhas,
    )

    # --- Figura: onde cada critério interrompeu a curva ---------------------
    fig, eixos = plt.subplots(1, len(ALPHAS), figsize=(4.4 * len(ALPHAS), 3.8), sharey=True)
    estilos = {config.EPSILONS[0]: "-", config.EPSILONS[1]: "--"}
    for eixo, alpha in zip(eixos, ALPHAS):
        for eps in config.EPSILONS:
            tr = treinos[(alpha, eps)]
            h = np.asarray(tr.historico_custo, dtype=float)
            eixo.plot(np.arange(len(h)), h - j_otimo, ls=estilos[eps], lw=1.8,
                      color=viz.CORES_ALPHA[alpha],
                      label=rf"$\epsilon$={eps:.0e} → {tr.epocas_executadas} épocas")
        eixo.set_yscale("log"); eixo.set_xscale("log")
        eixo.set_xlabel("época"); eixo.set_title(rf"$\alpha$ = {alpha:g}")
        eixo.legend(fontsize=8)
    eixos[0].set_ylabel(r"$J(\theta) - J^*$")
    fig.suptitle("Exp. 5 — quanto antes o critério para, mais longe do ótimo", y=1.03)
    viz.salvar(fig, "exp5_criterio_parada")

    resultado = {"J_otimo": j_otimo, "theta_otimo": list(theta_otimo), "casos": detalhes}
    io_utils.registrar("exp5_criterio_parada", resultado)
    return resultado
