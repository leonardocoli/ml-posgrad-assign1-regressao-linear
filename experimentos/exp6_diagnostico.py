"""Secao 6 -- diagnóstico de erro.

Trecho sob análise:
    theta[i] = theta[i] + alpha * gradient(i, theta, xs, ys)

a) Está correto? Não. O gradiente aponta na direção de MAIOR crescimento de J;
   somá-lo é subida do gradiente, que maximiza o custo.
b) O que acontece? O custo cresce a cada época e diverge para infinito.
c) Correção: trocar '+' por '-'.

Este módulo produz a evidência empírica dessas respostas.
"""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np

import config
from src import io_utils, viz
from src.analitico import diagnostico_convergencia
from src.dataset import gerar_base
from src.regressao import train_gradient_descent

ALPHA = 0.01     # com o sinal certo converge tranquilamente; é o sinal que decide o destino
EPOCAS = 20_000  # o suficiente para a versão errada estourar o float64 (~1.8e308)


def executar() -> dict:
    xs, ys, a, b, _ = gerar_base()
    diag = diagnostico_convergencia(xs)

    correto = train_gradient_descent(config.THETA_INICIAL, xs, ys, alpha=ALPHA,
                                     max_epochs=EPOCAS, backend="vetorizado",
                                     descendente=True)
    errado = train_gradient_descent(config.THETA_INICIAL, xs, ys, alpha=ALPHA,
                                    max_epochs=EPOCAS, backend="vetorizado",
                                    descendente=False)

    series = [
        (correto, r"correto: $\theta_i \leftarrow \theta_i - \alpha\,\partial J/\partial\theta_i$", "#55A868"),
        (errado, r"errado: $\theta_i \leftarrow \theta_i + \alpha\,\partial J/\partial\theta_i$", "#C44E52"),
    ]

    # Painel esquerdo: visão completa (a versão errada domina 300 ordens de
    # grandeza). Painel direito: zoom nas primeiras épocas, onde a versão correta
    # ainda é visível -- sem ele, a curva verde vira uma linha reta no rodapé.
    fig, (ax, ax_zoom) = plt.subplots(1, 2, figsize=(12.5, 4.6))
    for tr, rotulo, cor in series:
        # Teto de 1e100: 100 ordens de grandeza bastam para mostrar o crescimento
        # e não estouram o cálculo de ticks do matplotlib.
        epocas, custos = viz.serie_para_log(tr.historico_custo, teto=1e100)
        ax.plot(epocas, custos, lw=2, color=cor, label=rotulo)
        ax_zoom.plot(epocas[:501], custos[:501], lw=2, color=cor, label=rotulo)

    ax.set_yscale("log")
    ax.set_xlabel("época"); ax.set_ylabel(r"$J(\theta)$  (escala log)")
    ax.set_title(f"visão completa ({EPOCAS} épocas)")
    ax.legend(fontsize=8, loc="lower right")
    if errado.divergiu:
        # A curva vermelha é cortada em 1e100 para o gráfico; o estouro real do
        # float64 acontece bem depois. Deixar isso explícito evita má leitura.
        ax.annotate(f"curva cortada em $10^{{100}}$;\nestouro do float64 na época "
                    f"{len(errado.historico_custo) - 1}",
                    xy=(0.45, 0.55), xycoords="axes fraction", fontsize=8, color="#C44E52")

    ax_zoom.set_yscale("log"); ax_zoom.set_ylim(0.1, 1e4)
    ax_zoom.set_xlabel("época"); ax_zoom.set_ylabel(r"$J(\theta)$")
    ax_zoom.set_title("zoom: primeiras 500 épocas")

    fig.suptitle(rf"Secao 6 — efeito do sinal na atualização ($\alpha$ = {ALPHA})", y=1.02)
    viz.salvar(fig, "exp6_diagnostico_sinal")

    def _resumo(tr):
        h = np.asarray(tr.historico_custo, dtype=float)
        fin = h[np.isfinite(h)]
        return {
            "J_inicial": float(h[0]),
            "J_apos_10_epocas": float(h[min(10, len(h) - 1)]),
            "J_ultimo_finito": float(fin[-1]) if fin.size else None,
            "estourou": tr.divergiu,
            "epocas_ate_estourar": len(h) - 1 if tr.divergiu else None,
        }

    r_ok, r_ruim = _resumo(correto), _resumo(errado)
    # Na direção de maior curvatura, cada passo errado multiplica o desvio por
    # (1 + alpha*lambda_max): crescimento geométrico, não linear.
    fator = 1 + ALPHA * diag["lambda_max"]

    io_utils.emitir(
        "exp6_diagnostico_sinal",
        "Secao 6 — diagnóstico de erro: sinal da atualização",
        ["Versão", "J inicial", "J após 10 épocas", "Último J finito",
         "Estourou (inf)?", "Época do estouro"],
        [["- alpha * gradient (correto)", r_ok["J_inicial"], r_ok["J_apos_10_epocas"],
          r_ok["J_ultimo_finito"], "não", "—"],
         ["+ alpha * gradient (errado)", r_ruim["J_inicial"], r_ruim["J_apos_10_epocas"],
          r_ruim["J_ultimo_finito"], "sim" if r_ruim["estourou"] else "não",
          r_ruim["epocas_ate_estourar"] or "—"]],
    )

    resultado = {
        "alpha": ALPHA,
        "correto": r_ok,
        "errado": r_ruim,
        "fator_de_crescimento_por_epoca": fator,
        "lambda_max": diag["lambda_max"],
        "resposta_a": "Não. O gradiente aponta na direção de maior crescimento de J; "
                      "somá-lo é ascensão do gradiente, que maximiza o custo.",
        "resposta_b": "O custo cresce monotonicamente e diverge para infinito "
                      "(overflow numérico em poucas dezenas de épocas).",
        "resposta_c": "theta[i] = theta[i] - alpha * gradient(i, theta, xs, ys)",
    }
    io_utils.registrar("exp6_diagnostico_sinal", resultado)
    return resultado
