"""Experimento 4 (secao 5.4) -- normalização da entrada.

x_norm = (x - média) / desvio. A pergunta central é *por que* a escala afeta o
descenso do gradiente: ela muda os autovalores da Hessiana, e são eles que
limitam o passo máximo e a velocidade.
"""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np

import config
from src import io_utils, viz
from src.analitico import diagnostico_convergencia, equacao_normal
from src.dataset import gerar_base
from src.normalizacao import desnormalizar_theta, normalizar
from src.regressao import J, train_gradient_descent

TOLERANCIA_RELATIVA = 1e-3


def _epocas_ate(historico, limiar) -> int | None:
    h = np.asarray(historico, dtype=float)
    abaixo = np.flatnonzero(np.isfinite(h) & (h <= limiar))
    return int(abaixo[0]) if abaixo.size else None


def executar() -> dict:
    xs, ys, a, b, _ = gerar_base()
    x_norm, mu, s = normalizar(xs)

    diag_orig = diagnostico_convergencia(xs)
    diag_norm = diagnostico_convergencia(x_norm)

    j_otimo = J(equacao_normal(xs, ys), xs, ys)
    limiar = j_otimo * (1 + TOLERANCIA_RELATIVA)

    cenarios = {"sem normalização": xs, "com normalização": x_norm}
    treinos = {
        nome: {alpha: train_gradient_descent(config.THETA_INICIAL, entrada, ys,
                                             alpha=alpha, max_epochs=config.MAX_EPOCAS,
                                             backend="vetorizado")
               for alpha in config.TAXAS_APRENDIZAGEM}
        for nome, entrada in cenarios.items()
    }

    # --- Figura 4a: curvas de custo lado a lado ------------------------------
    fig, eixos = plt.subplots(1, 2, figsize=(12, 4.6), sharey=True)
    for eixo, (nome, por_alpha) in zip(eixos, treinos.items()):
        diag = diag_orig if nome.startswith("sem") else diag_norm
        for alpha, tr in por_alpha.items():
            epocas, custos = viz.serie_para_log(tr.historico_custo)
            eixo.plot(epocas, custos, lw=1.8, color=viz.CORES_ALPHA[alpha],
                      label=f"$\\alpha$={alpha:g}" + (" (diverge)" if tr.divergiu else ""))
        eixo.axhline(j_otimo, ls=":", lw=1.4, color=viz.COR_VERDADEIRA)
        eixo.set_yscale("log"); eixo.set_xlabel("época")
        eixo.set_title(f"{nome}\n"
                       rf"$\kappa$={diag['kappa']:.2f}, $\alpha_{{crit}}$={diag['alpha_critico']:.2f}")
        eixo.legend(fontsize=8)
    eixos[0].set_ylabel(r"$J(\theta)$  (escala log)")
    fig.suptitle("Exp. 4 — normalizar amplia o intervalo de alphas utilizáveis", y=1.02)
    viz.salvar(fig, "exp4_custo_com_e_sem_normalizacao")

    # --- Figura 4b: as curvas de nível de J, que é o mecanismo real ---------
    # alpha intermediário: estável nos dois cenários (0.5 < 0.653 e < 2.0), então
    # a diferença visível vem só do condicionamento, não da estabilidade.
    ALPHA_TRAJETORIA, PASSOS = 0.5, 25

    fig2, eixos2 = plt.subplots(1, 2, figsize=(11, 5))
    for eixo, (nome, entrada) in zip(eixos2, cenarios.items()):
        centro = equacao_normal(entrada, ys)
        g0 = np.linspace(centro[0] - 2.5, centro[0] + 2.5, 140)
        g1 = np.linspace(centro[1] - 2.5, centro[1] + 2.5, 140)
        G0, G1 = np.meshgrid(g0, g1)
        # J avaliada de uma vez sobre a grade inteira de hipóteses
        E = G0[..., None] + G1[..., None] * entrada[None, None, :] - ys[None, None, :]
        Z = (E ** 2).sum(axis=-1) / (2 * len(entrada))
        eixo.contour(G0, G1, Z, levels=np.geomspace(Z.min() + 1e-6, Z.max(), 18),
                     cmap="viridis", linewidths=0.9, zorder=1)

        traj = train_gradient_descent(config.THETA_INICIAL, entrada, ys,
                                      alpha=ALPHA_TRAJETORIA, max_epochs=PASSOS,
                                      backend="vetorizado",
                                      epocas_snapshot=tuple(range(PASSOS + 1)))
        pontos = np.array([traj.snapshots[k] for k in sorted(traj.snapshots)])
        eixo.plot(pontos[:, 0], pontos[:, 1], "o-", ms=3.5, lw=1.3,
                  color=viz.COR_APRENDIDA, zorder=3,
                  label=rf"trajetória do GD ($\alpha$={ALPHA_TRAJETORIA})")
        eixo.scatter([centro[0]], [centro[1]], marker="*", s=230,
                     color=viz.COR_VERDADEIRA, zorder=4, label="mínimo")

        # Aspecto igual: sem isso a diferença elipse/círculo vira artefato de escala.
        eixo.set_aspect("equal", adjustable="box")
        eixo.set_xlabel(r"$\theta_0$"); eixo.set_ylabel(r"$\theta_1$")
        diag = diag_orig if nome.startswith("sem") else diag_norm
        eixo.set_title(f"{nome} — $\\kappa$={diag['kappa']:.2f}")
        eixo.legend(fontsize=8, loc="lower right", frameon=True, framealpha=0.9)
    fig2.suptitle(r"Exp. 4 — curvas de nível de $J$: elípticas vs. circulares", y=1.0)
    viz.salvar(fig2, "exp4_curvas_de_nivel")

    # --- Tabela --------------------------------------------------------------
    linhas, detalhes = [], {}
    for nome, por_alpha in treinos.items():
        for alpha, tr in por_alpha.items():
            epocas = _epocas_ate(tr.historico_custo, limiar)
            # theta no espaço normalizado precisa voltar para comparar com a e b
            if tr.divergiu:
                theta_comparavel = (float("nan"), float("nan"))
            elif nome.startswith("com"):
                theta_comparavel = desnormalizar_theta(tr.theta, mu, s)
            else:
                theta_comparavel = tr.theta

            linhas.append([
                nome, f"{alpha:g}",
                "divergiu" if tr.divergiu else "ok",
                epocas if epocas is not None else "> 5000",
                tr.custo_final if np.isfinite(tr.custo_final) else float("inf"),
                theta_comparavel[0], theta_comparavel[1],
            ])
            detalhes[f"{nome}|{alpha:g}"] = {
                "divergiu": tr.divergiu,
                "epocas_ate_J_otimo": epocas,
                "custo_final": tr.custo_final if np.isfinite(tr.custo_final) else None,
                "theta_no_espaco_original": (None if tr.divergiu else list(theta_comparavel)),
            }

    io_utils.emitir(
        "exp4_normalizacao",
        "Experimento 4 — convergência com e sem normalização",
        ["Cenário", "alpha", "Situação", "Épocas até J*", "J final",
         "theta_0 (esc. original)", "theta_1 (esc. original)"],
        linhas,
    )

    io_utils.emitir(
        "exp4_condicionamento",
        "Experimento 4 — por que a escala importa (Hessiana de J)",
        ["Cenário", "lambda_min", "lambda_max", "kappa = lmax/lmin",
         "alpha_critico = 2/lmax", "alpha_otimo"],
        [["sem normalização", diag_orig["lambda_min"], diag_orig["lambda_max"],
          diag_orig["kappa"], diag_orig["alpha_critico"], diag_orig["alpha_otimo"]],
         ["com normalização", diag_norm["lambda_min"], diag_norm["lambda_max"],
          diag_norm["kappa"], diag_norm["alpha_critico"], diag_norm["alpha_otimo"]]],
    )

    # Taxa de convergência assintótica: max_k |1 - alpha*lambda_k|. < 1 encolhe,
    # > 1 diverge. Esta tabela mostra que, para os alphas já estáveis, normalizar
    # NÃO altera a taxa -- o ganho é só no teto de alpha.
    linhas_taxa, taxas = [], {}
    for alpha in config.TAXAS_APRENDIZAGEM:
        r_orig = max(abs(1 - alpha * diag_orig["lambda_min"]),
                     abs(1 - alpha * diag_orig["lambda_max"]))
        r_norm = max(abs(1 - alpha * diag_norm["lambda_min"]),
                     abs(1 - alpha * diag_norm["lambda_max"]))
        linhas_taxa.append([
            f"{alpha:g}", r_orig, r_norm,
            "diverge" if r_orig >= 1 else "converge",
            "diverge" if r_norm >= 1 else "converge",
            "sim" if abs(r_orig - r_norm) < 1e-12 else "não",
        ])
        taxas[f"{alpha:g}"] = {"sem_normalizacao": r_orig, "com_normalizacao": r_norm}

    io_utils.emitir(
        "exp4_taxas_de_convergencia",
        "Experimento 4 — taxa assintótica max|1 - alpha*lambda| (teórica)",
        ["alpha", "Taxa sem norm.", "Taxa com norm.", "Sem norm.", "Com norm.",
         "Taxas iguais?"],
        linhas_taxa,
    )

    resultado = {
        "media_x": mu, "desvio_x": s,
        "diagnostico_sem_normalizacao": diag_orig,
        "diagnostico_com_normalizacao": diag_norm,
        "J_otimo": j_otimo,
        "por_cenario": detalhes,
        "taxas_assintoticas": taxas,
        "observacao": "lambda_min = 1 nos dois cenários (x_barra = 0 torna H "
                      "diagonal, e reescalar x não afeta a direção de theta_0). "
                      "Logo a taxa assintótica é idêntica para todo alpha estável: "
                      "normalizar aqui eleva o teto de alpha, não a velocidade.",
    }
    io_utils.registrar("exp4_normalizacao", resultado)
    return resultado
