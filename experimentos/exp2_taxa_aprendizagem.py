"""Experimento 2 (secao 5.2) -- efeito da taxa de aprendizagem.

Responde: quais alphas convergem, qual diverge, qual é lento, qual é o melhor
compromisso. A previsão teórica é alpha_critico = 2/lambda_max.
"""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np

import config
from src import io_utils, viz
from src.analitico import diagnostico_convergencia, equacao_normal
from src.dataset import gerar_base
from src.regressao import J, train_gradient_descent

# Custo alcançado tem de estar dentro deste fator de J* para contar como "convergiu".
TOLERANCIA_RELATIVA = 1e-3


def executar() -> dict:
    xs, ys, a, b, _ = gerar_base()
    diag = diagnostico_convergencia(xs)
    j_otimo = J(equacao_normal(xs, ys), xs, ys)
    limiar = j_otimo * (1 + TOLERANCIA_RELATIVA)

    treinos = {
        alpha: train_gradient_descent(config.THETA_INICIAL, xs, ys, alpha=alpha,
                                      max_epochs=config.MAX_EPOCAS, backend="vetorizado")
        for alpha in config.TAXAS_APRENDIZAGEM
    }

    # --- Figura 2a: todas as curvas de custo sobrepostas (eixo y log) --------
    # Teto no eixo y: a curva divergente chega a 1e300 e, sem corte, achataria
    # todas as outras contra o eixo. Ela sai por cima do gráfico, que é o recado.
    TETO_Y = 1e4

    # Dois eixos x: linear mostra o horizonte de 5000 épocas; log revela as
    # primeiras dezenas, onde alpha=0.1 e 0.01 se separam.
    fig, (ax, ax_log) = plt.subplots(1, 2, figsize=(12.5, 4.8), sharey=True)
    for eixo in (ax, ax_log):
        for alpha, tr in treinos.items():
            epocas, custos = viz.serie_para_log(tr.historico_custo)
            rotulo = f"$\\alpha$ = {alpha:g}" + (" (diverge)" if tr.divergiu else "")
            eixo.plot(epocas, custos, lw=1.8, color=viz.CORES_ALPHA[alpha], label=rotulo)
        eixo.axhline(j_otimo, ls=":", lw=1.6, color=viz.COR_VERDADEIRA,
                     label=rf"$J^*$ = {j_otimo:.4f} (mínimo alcançável)")
        eixo.set_yscale("log")
        eixo.set_ylim(j_otimo * 0.7, TETO_Y)
        eixo.set_xlabel("época")

    ax.set_ylabel(r"$J(\theta)$  (escala log)")
    ax.set_title("época em escala linear")
    ax_log.set_xscale("log"); ax_log.set_xlim(1, config.MAX_EPOCAS)
    ax_log.set_title("época em escala log")
    ax_log.legend(fontsize=9)
    fig.suptitle(rf"Exp. 2 — custo por época ($\alpha_{{crit}}$ = 2/$\lambda_{{max}}$ "
                 rf"= {diag['alpha_critico']:.3f})", y=1.02)
    viz.salvar(fig, "exp2_custo_todas_taxas")

    # --- Figura 2b: um painel por alpha, para ver a forma de cada curva ------
    fig2, eixos = plt.subplots(1, len(config.TAXAS_APRENDIZAGEM),
                               figsize=(3.2 * len(config.TAXAS_APRENDIZAGEM), 3.3),
                               sharey=True)
    for eixo, (alpha, tr) in zip(eixos, treinos.items()):
        epocas, custos = viz.serie_para_log(tr.historico_custo)
        eixo.plot(epocas, custos, lw=1.8, color=viz.CORES_ALPHA[alpha])
        eixo.axhline(j_otimo, ls=":", lw=1.2, color=viz.COR_VERDADEIRA)
        eixo.set_yscale("log"); eixo.set_ylim(j_otimo * 0.7, 1e4)
        eixo.set_xlabel("época")
        estado = "DIVERGE" if tr.divergiu else f"J={tr.custo_final:.4f}"
        eixo.set_title(f"$\\alpha$={alpha:g}\n{estado}", fontsize=10)
    eixos[0].set_ylabel(r"$J(\theta)$")
    fig2.suptitle("Exp. 2 — comportamento individual de cada taxa", y=1.04)
    viz.salvar(fig2, "exp2_paineis_por_taxa")

    # --- Tabela --------------------------------------------------------------
    linhas, detalhes = [], {}
    for alpha, tr in treinos.items():
        historico = np.asarray(tr.historico_custo, dtype=float)
        abaixo = np.flatnonzero(np.isfinite(historico) & (historico <= limiar))
        epocas_ate_convergir = int(abaixo[0]) if abaixo.size else None

        if tr.divergiu:
            situacao = "divergiu"
        elif epocas_ate_convergir is not None:
            situacao = "convergiu"
        else:
            situacao = "convergindo (lento)"

        linhas.append([
            f"{alpha:g}",
            "sim" if alpha < diag["alpha_critico"] else "não",
            situacao,
            epocas_ate_convergir if epocas_ate_convergir is not None else "> 5000",
            tr.custo_final if np.isfinite(tr.custo_final) else float("inf"),
            tr.theta[0] if not tr.divergiu else float("inf"),
            tr.theta[1] if not tr.divergiu else float("inf"),
        ])
        detalhes[f"{alpha:g}"] = {
            "estavel_pela_teoria": bool(alpha < diag["alpha_critico"]),
            "divergiu": tr.divergiu,
            "epocas_ate_J_otimo": epocas_ate_convergir,
            "custo_final": tr.custo_final if np.isfinite(tr.custo_final) else None,
            "theta_final": None if tr.divergiu else list(tr.theta),
            "epoca_do_estouro": len(tr.historico_custo) - 1 if tr.divergiu else None,
        }

    io_utils.emitir(
        "exp2_taxas_aprendizagem",
        "Experimento 2 — taxas de aprendizagem (5000 épocas)",
        ["alpha", "alpha < alpha_crit?", "Situação", "Épocas até J*",
         "J final", "theta_0", "theta_1"],
        linhas,
    )

    # --- item (b): a evidência da OSCILAÇÃO --------------------------------
    # O gráfico de J não mostra e não pode mostrar oscilação: J é quadrática no
    # erro, logo cresce monotonicamente mesmo quando theta_1 salta de um lado ao
    # outro do mínimo. A oscilação só aparece acompanhando os parâmetros.
    # Com alpha=0.9 o erro de theta_1 é multiplicado por 1 - alpha*lambda_max
    # = -1.7545 a cada época: módulo > 1 diverge, sinal negativo oscila.
    # Já theta_0 tem fator 1 - 0.9*1.0 = 0.1 e converge normalmente -- a
    # estabilidade é propriedade de cada autovalor, não do passo isolado.
    N_OSC = 7
    osc = train_gradient_descent(
        config.THETA_INICIAL, xs, ys, alpha=0.9, max_epochs=N_OSC,
        backend="vetorizado", epocas_snapshot=tuple(range(N_OSC + 1)),
    )
    t1_otimo = equacao_normal(xs, ys)[1]
    fator_teorico = 1 - 0.9 * diag["lambda_max"]

    linhas_osc, detalhe_osc = [], []
    for e in range(N_OSC + 1):
        t0, t1 = osc.snapshots[e]
        erro = t1 - t1_otimo
        anterior = osc.snapshots[e - 1][1] - t1_otimo if e else None
        razao = erro / anterior if anterior else None
        linhas_osc.append([e, t0, t1, erro, "—" if razao is None else f"{razao:.4f}"])
        detalhe_osc.append({"epoca": e, "theta_0": t0, "theta_1": t1,
                            "erro_theta_1": erro, "razao": razao})

    io_utils.emitir(
        "exp2_oscilacao_alpha09",
        "Experimento 2 (b) — a oscilação com alpha = 0.9 (primeiras épocas)",
        ["Época", "theta_0", "theta_1", "erro theta_1", "razão c/ época anterior"],
        linhas_osc,
    )

    convergiram = [al for al, d in detalhes.items() if d["epocas_ate_J_otimo"] is not None]
    melhor = min(convergiram, key=lambda al: detalhes[al]["epocas_ate_J_otimo"]) if convergiram else None

    resultado = {
        "alpha_critico_teorico": diag["alpha_critico"],
        "alpha_otimo_teorico": diag["alpha_otimo"],
        "kappa": diag["kappa"],
        "lambda_min": diag["lambda_min"],
        "lambda_max": diag["lambda_max"],
        "J_otimo": j_otimo,
        "por_alpha": detalhes,
        "melhor_compromisso": melhor,
        "oscilacao_alpha09": {
            "fator_teorico": fator_teorico,
            "theta_1_otimo": t1_otimo,
            "fator_theta_0": 1 - 0.9 * diag["lambda_min"],
            "por_epoca": detalhe_osc,
            "observacao": "razão constante e negativa: |.| > 1 diverge, sinal < 0 "
                          "oscila. theta_0 converge no mesmo treino (fator 0.1), "
                          "logo a estabilidade é por autovalor, não do passo.",
        },
    }
    io_utils.registrar("exp2_taxa_aprendizagem", resultado)
    return resultado
