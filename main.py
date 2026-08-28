"""Ponto de entrada: roda os experimentos e escreve tudo em outputs/."""

from __future__ import annotations

import argparse
import os
import sys
import time

import config
from src import io_utils, viz
from src.analitico import (custo_minimo_esperado, diagnostico_convergencia,
                           erros_padrao)
from src.dataset import gerar_base

EXPERIMENTOS = {
    "1": ("Exp. 1 — visualização do treinamento", "experimentos.exp1_visualizacao"),
    "2": ("Exp. 2 — taxa de aprendizagem", "experimentos.exp2_taxa_aprendizagem"),
    "3": ("Exp. 3 — comparação com parâmetros verdadeiros", "experimentos.exp3_parametros"),
    "4": ("Exp. 4 — normalização dos dados", "experimentos.exp4_normalizacao"),
    "5": ("Exp. 5 — critério de parada", "experimentos.exp5_criterio_parada"),
    "6": ("Secao 6 — diagnóstico de erro", "experimentos.exp6_diagnostico"),
    "7": ("Secao 7 — laço vs. vetorizado", "experimentos.exp7_benchmark"),
}


def _cabecalho() -> None:
    b = config.resumo_base()
    print("=" * 72)
    print(f"  Regressão linear — descenso do gradiente")
    print(f"  {b['aluno']} — matrícula {b['matricula']} "
          f"(d1={b['d1_penultimo_digito']}, d2={b['d2_ultimo_digito']})")
    print(f"  f_true(x) = {b['a_true_intercepto']:.2f} {b['b_true_inclinacao']:+.2f}x   "
          f"sigma = {b['sigma_ruido']:.2f}   seed = {b['seed']}")
    print("=" * 72)


def _registrar_referencias() -> None:
    """Constantes teóricas que servem de gabarito para todos os experimentos."""
    xs, _, _, _, sigma = gerar_base()
    diag = diagnostico_convergencia(xs)
    se = erros_padrao(xs, sigma)
    io_utils.registrar("base", config.resumo_base())
    io_utils.registrar("referencias_teoricas", {
        **diag,
        **se,
        "J_minimo_esperado": custo_minimo_esperado(sigma, len(xs)),
        "sigma2_sobre_2": sigma ** 2 / 2,
    })
    io_utils.emitir(
        "referencias_teoricas",
        "Referências teóricas (previsões antes de rodar)",
        ["Grandeza", "Valor", "Significado"],
        [["lambda_min", diag["lambda_min"], "menor curvatura de J"],
         ["lambda_max", diag["lambda_max"], "maior curvatura de J"],
         ["kappa", diag["kappa"], "condicionamento: 1 = ideal"],
         ["alpha_critico", diag["alpha_critico"], "GD diverge acima disto"],
         ["alpha_otimo", diag["alpha_otimo"], "passo de convergência mais rápida"],
         ["J* esperado", custo_minimo_esperado(sigma, len(xs)),
          "piso de custo imposto pelo ruído (~sigma^2/2)"],
         ["EP(theta_0)", se["se_theta0"], "incerteza esperada no intercepto"],
         ["EP(theta_1)", se["se_theta1"], "incerteza esperada na inclinação"]],
    )


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Exercício de regressão linear — UFSC")
    parser.add_argument("--experimentos", default="todos",
                        help="lista separada por vírgula (ex.: 1,2,4) ou 'todos'")
    parser.add_argument("--saida", default=None, help="diretório de saída")
    args = parser.parse_args(argv)

    if args.saida:
        config.DIR_SAIDA = args.saida

    escolhidos = (list(EXPERIMENTOS) if args.experimentos == "todos"
                  else [e.strip() for e in args.experimentos.split(",")])
    desconhecidos = [e for e in escolhidos if e not in EXPERIMENTOS]
    if desconhecidos:
        parser.error(f"experimento(s) inexistente(s): {', '.join(desconhecidos)}")

    viz.aplicar_estilo()
    os.makedirs(config.DIR_SAIDA, exist_ok=True)

    _cabecalho()
    _registrar_referencias()

    inicio = time.perf_counter()
    for chave in escolhidos:
        titulo, modulo = EXPERIMENTOS[chave]
        print(f"\n>>> {titulo}")
        t0 = time.perf_counter()
        __import__(modulo, fromlist=["executar"]).executar()
        print(f"    concluído em {time.perf_counter() - t0:.2f}s")

    caminho_json = io_utils.escrever_resultados_json()
    caminho_md = io_utils.escrever_resultados_md()

    print("\n" + "=" * 72)
    print(f"  Tempo total: {time.perf_counter() - inicio:.2f}s")
    print(f"  Figuras : {os.path.join(config.DIR_SAIDA, 'figuras')}/  (svg, pdf, png)")
    print(f"  Tabelas : {os.path.join(config.DIR_SAIDA, 'tabelas')}/  (csv)")
    print(f"  Números : {caminho_json}")
    print(f"  Resumo  : {caminho_md}")
    print("=" * 72)
    return 0


if __name__ == "__main__":
    sys.exit(main())
