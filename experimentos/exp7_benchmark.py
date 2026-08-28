"""Secao 7 -- implementação adicional: laço `for` vs. NumPy vetorizado.

Medimos uma avaliação completa de custo + gradiente (uma época de batch GD) para
m = 100, 10.000 e 100.000. Ambas as versões são O(m); o que muda é a constante.
"""

from __future__ import annotations

import time

import matplotlib.pyplot as plt
import numpy as np

import config
from src import io_utils, viz
from src.dataset import gerar_base_sintetica
from src.regressao import custo_e_gradiente
from src.vetorizado import custo_e_gradiente_vec

THETA = (0.5, -0.5)


def _cronometrar(fn, xs, ys, repeticoes: int, alvo_segundos: float = 0.15) -> float:
    """Tempo por chamada, em segundos.

    Duas decisões que importam para o número ser confiável:
    1. Cronometrar um LOTE de k chamadas e dividir por k. Uma chamada isolada
       do vetorizado dura microssegundos -- na mesma ordem do próprio relógio.
       k é calibrado para cada lote durar ~alvo_segundos.
    2. Usar o MÍNIMO entre as repetições, não a média. Ruído do escalonador só
       pode ADICIONAR tempo, então o mínimo é a melhor estimativa do custo real.
    """
    for _ in range(2):
        fn(THETA, xs, ys)  # aquecimento: alocações e cache quentes

    t0 = time.perf_counter()
    fn(THETA, xs, ys)
    uma = max(time.perf_counter() - t0, 1e-9)
    k = max(1, int(alvo_segundos / uma))

    tempos = []
    for _ in range(repeticoes):
        t0 = time.perf_counter()
        for _ in range(k):
            fn(THETA, xs, ys)
        tempos.append((time.perf_counter() - t0) / k)
    return min(tempos)


def executar() -> dict:
    linhas, detalhes = [], {}
    tamanhos, t_laco, t_vec = [], [], []

    for m in config.TAMANHOS_BENCHMARK:
        xs, ys = gerar_base_sintetica(m)
        seg_laco = _cronometrar(custo_e_gradiente, xs, ys, config.REPETICOES_BENCHMARK)
        seg_vec = _cronometrar(custo_e_gradiente_vec, xs, ys, config.REPETICOES_BENCHMARK)

        # Os dois têm de calcular a MESMA coisa; senão o benchmark não vale nada.
        assert np.allclose(custo_e_gradiente(THETA, xs, ys),
                           custo_e_gradiente_vec(THETA, xs, ys), rtol=1e-10)

        speedup = seg_laco / seg_vec
        tamanhos.append(m); t_laco.append(seg_laco); t_vec.append(seg_vec)
        linhas.append([m, seg_laco * 1e3, seg_vec * 1e3, speedup,
                       seg_laco / m * 1e9, seg_vec / m * 1e9])
        detalhes[str(m)] = {
            "segundos_laco": seg_laco,
            "segundos_vetorizado": seg_vec,
            "speedup": speedup,
            "ns_por_ponto_laco": seg_laco / m * 1e9,
            "ns_por_ponto_vetorizado": seg_vec / m * 1e9,
        }

    io_utils.emitir(
        "exp7_benchmark",
        "Secao 7 — tempo de uma avaliação de custo + gradiente",
        ["m (pontos)", "Laço (ms)", "Vetorizado (ms)", "Speedup (x)",
         "ns/ponto (laço)", "ns/ponto (vetorizado)"],
        linhas,
    )

    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(11, 4.2))
    ax.plot(tamanhos, np.array(t_laco) * 1e3, "o-", lw=2, color="#C44E52", label="laço `for`")
    ax.plot(tamanhos, np.array(t_vec) * 1e3, "s-", lw=2, color="#4C72B0", label="NumPy vetorizado")
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlabel("m (número de pontos)"); ax.set_ylabel("tempo por avaliação (ms)")
    ax.set_title("Custo + gradiente: tempo absoluto")
    ax.legend(fontsize=9)

    speedups = np.array(t_laco) / np.array(t_vec)
    posicoes = np.arange(len(tamanhos))
    barras = ax2.bar(posicoes, speedups, color="#55A868", width=0.55)
    ax2.bar_label(barras, fmt="%.0fx", fontsize=9, padding=3)
    ax2.set_xticks(posicoes, [f"{m:,}".replace(",", ".") for m in tamanhos])
    ax2.set_ylim(0, speedups.max() * 1.18)
    ax2.set_xlabel("m (número de pontos)"); ax2.set_ylabel("speedup (x)")
    ax2.set_title("Ganho da vetorização")
    fig.suptitle("Secao 7 — ambas são O(m); o que muda é a constante", y=1.02)
    viz.salvar(fig, "exp7_benchmark")

    resultado = {
        "theta_usado": list(THETA),
        "por_tamanho": detalhes,
        "speedup_maximo": max(d["speedup"] for d in detalhes.values()),
    }
    io_utils.registrar("exp7_benchmark", resultado)
    return resultado
