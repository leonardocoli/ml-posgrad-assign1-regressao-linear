"""Estilo comum e salvamento de figuras em múltiplos formatos."""

from __future__ import annotations

import os

import matplotlib
matplotlib.use("Agg")            # sem display dentro do container
import matplotlib.pyplot as plt  # noqa: E402

import config  # noqa: E402

# Paleta fixa por taxa de aprendizagem, para que a mesma cor signifique o mesmo
# alpha em todos os gráficos do relatório.
CORES_ALPHA = {
    0.9: "#C44E52",
    0.1: "#4C72B0",
    0.01: "#55A868",
    0.001: "#CCB974",
    0.0001: "#8172B2",
}

COR_VERDADEIRA = "#111111"
COR_APRENDIDA = "#C44E52"
COR_DADOS = "#4C72B0"


def aplicar_estilo() -> None:
    plt.rcParams.update({
        "figure.dpi": 110,
        "savefig.bbox": "tight",
        "axes.grid": True,
        "grid.alpha": 0.25,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "font.size": 10,
        "legend.frameon": False,
    })


def serie_para_log(historico, teto: float = 1e12):
    """Prepara uma curva de custo para eixo log.

    Curvas divergentes chegam a ~1e300 e fazem o matplotlib estourar ao calcular
    os ticks. Cortamos no teto: o que importa visualmente é que a curva sobe e
    sai da escala, não o valor exato do estouro.
    """
    import numpy as np

    h = np.asarray(historico, dtype=float)
    epocas = np.arange(len(h))
    valido = np.isfinite(h) & (h > 0) & (h <= teto)
    if valido.any():
        ultimo = int(np.flatnonzero(valido)[-1]) + 1
        return epocas[:ultimo][valido[:ultimo]], h[:ultimo][valido[:ultimo]]
    return epocas[:0], h[:0]


def salvar(fig, nome: str) -> list[str]:
    """Salva a figura em svg + pdf (vetorial, para o relatório) e png (preview)."""
    destino = os.path.join(config.DIR_SAIDA, "figuras")
    os.makedirs(destino, exist_ok=True)
    caminhos = []
    for ext in config.FORMATOS_FIGURA:
        caminho = os.path.join(destino, f"{nome}.{ext}")
        fig.savefig(caminho, dpi=config.DPI_PNG if ext == "png" else None)
        caminhos.append(caminho)
    plt.close(fig)
    return caminhos
