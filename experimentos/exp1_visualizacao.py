"""Experimento 1 (secao 5.1) -- visualização do treinamento.

Pergunta a responder: a reta aprendida se aproxima da verdadeira? Por que não
passa por todos os pontos?
"""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np

import config
from src import io_utils, viz
from src.analitico import (custo_minimo_esperado, desvio_custo_minimo,
                           equacao_normal)
from src.dataset import gerar_base
from src.regressao import J, h, print_modelo, train_gradient_descent

ALPHA = 0.1  # dentro do limite estável (alpha_critico ~ 0.653) e o mais rápido do conjunto


def executar() -> dict:
    xs, ys, a, b, sigma = gerar_base()

    # Backend "laco": esta é a implementação de referência do enunciado.
    treino = train_gradient_descent(
        config.THETA_INICIAL, xs, ys,
        alpha=ALPHA, max_epochs=config.MAX_EPOCAS,
        backend="laco", epocas_snapshot=config.EPOCAS_SNAPSHOT,
    )

    # --- Figura 1a: evolução da reta ao longo das épocas --------------------
    fig, ax = plt.subplots(figsize=(8, 5))
    grade = np.linspace(xs.min(), xs.max(), 200)
    ax.scatter(xs, ys, s=20, alpha=0.5, color=viz.COR_DADOS,
               label=r"dados $(x^{(i)}, y^{(i)})$", zorder=2)

    mapa = plt.cm.viridis(np.linspace(0.15, 0.9, len(config.EPOCAS_SNAPSHOT)))
    for cor, epoca in zip(mapa, config.EPOCAS_SNAPSHOT):
        theta = treino.snapshots[epoca]
        custo = J(theta, xs, ys)
        ax.plot(grade, h(grade, theta), lw=1.9, color=cor, zorder=3,
                label=rf"{epoca} épocas: $\theta$=({theta[0]:.2f}, {theta[1]:.2f}), $J$={custo:.3f}")

    ax.plot(grade, a + b * grade, lw=2.6, ls="--", color=viz.COR_VERDADEIRA, zorder=4,
            label=rf"verdadeira $f_{{true}}$: ${a:.2f}{b:+.2f}x$")
    ax.set_xlabel("$x$"); ax.set_ylabel("$y$")
    ax.set_title(rf"Exp. 1 — reta aprendida ao longo do treinamento ($\alpha$={ALPHA})")
    ax.legend(fontsize=8, loc="upper left")
    viz.salvar(fig, "exp1_evolucao_reta")

    # --- Figura 1b: print_modelo (função obrigatória do enunciado) -----------
    fig2, ax2 = plt.subplots(figsize=(7.5, 4.8))
    print_modelo(treino.theta, xs, ys, a, b, ax=ax2,
                 titulo=f"Exp. 1 — modelo final após {config.MAX_EPOCAS} épocas")
    viz.salvar(fig2, "exp1_print_modelo")

    # --- Figura 1c: resíduos, a evidência do piso de custo -------------------
    residuos = ys - h(xs, treino.theta)
    fig3, (axl, axr) = plt.subplots(1, 2, figsize=(10, 3.8))
    axl.axhline(0, color=viz.COR_VERDADEIRA, lw=1)
    axl.scatter(xs, residuos, s=18, alpha=0.6, color=viz.COR_DADOS)
    axl.set_xlabel("$x$"); axl.set_ylabel(r"$y^{(i)} - h_\theta(x^{(i)})$")
    axl.set_title("Resíduos: sem estrutura restante")
    axr.hist(residuos, bins=18, color=viz.COR_DADOS, alpha=0.75, density=True)
    grade_r = np.linspace(residuos.min(), residuos.max(), 200)
    axr.plot(grade_r, np.exp(-grade_r**2 / (2 * sigma**2)) / (sigma * np.sqrt(2 * np.pi)),
             color=viz.COR_APRENDIDA, lw=2, label=rf"$N(0, {sigma:.2f}^2)$ teórica")
    axr.set_title("Distribuição dos resíduos"); axr.legend(fontsize=8)
    viz.salvar(fig3, "exp1_residuos")

    # --- Tabela --------------------------------------------------------------
    linhas = []
    for epoca in config.EPOCAS_SNAPSHOT:
        t = treino.snapshots[epoca]
        linhas.append([epoca, t[0], t[1], J(t, xs, ys), abs(a - t[0]), abs(b - t[1])])
    io_utils.emitir(
        "exp1_snapshots",
        f"Experimento 1 — evolução dos parâmetros (alpha = {ALPHA})",
        ["Época", "theta_0", "theta_1", "J(theta)", "Erro em theta_0", "Erro em theta_1"],
        linhas,
    )

    j_otimo = J(equacao_normal(xs, ys), xs, ys)
    j_esperado = custo_minimo_esperado(sigma, len(xs))
    sd_j = desvio_custo_minimo(sigma, len(xs))

    io_utils.emitir(
        "exp1_piso_de_custo",
        "Experimento 1 — por que J não chega a zero",
        ["Grandeza", "Valor", "Origem"],
        [["J* observado (equação normal)", j_otimo, "mínimo real desta base"],
         ["J* esperado = (sigma²/2)(1-2/m)", j_esperado, "previsão teórica"],
         ["desvio-padrão de J*", sd_j, "flutuação entre realizações da base"],
         ["diferença em desvios-padrão", (j_otimo - j_esperado) / sd_j,
          "|valor| < 2 => compatível com o acaso"],
         ["sigma²/2 (limite com m -> infinito)", sigma**2 / 2, "piso imposto pelo ruído"],
         ["desvio dos resíduos observado", float(residuos.std()), "compare com sigma"],
         ["sigma verdadeiro", sigma, "usado na geração dos dados"]],
    )

    resultado = {
        "alpha": ALPHA,
        "theta_final": list(treino.theta),
        "custo_final": treino.custo_final,
        "custo_minimo_alcancavel": j_otimo,
        "custo_minimo_esperado_teorico": j_esperado,
        "desvio_padrao_custo_minimo": sd_j,
        "diferenca_em_desvios_padrao": (j_otimo - j_esperado) / sd_j,
        "sigma2_sobre_2": sigma**2 / 2,
        "desvio_residuos": float(residuos.std()),
        "snapshots": {str(k): list(v) for k, v in treino.snapshots.items()},
    }
    io_utils.registrar("exp1_visualizacao", resultado)
    return resultado
