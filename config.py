"""Parâmetros do enunciado num único lugar. Overridable por variável de ambiente."""

from __future__ import annotations

import os

# --- Identificação (secao 8) ------------------------------------------------
ALUNO = os.environ.get("ALUNO", "Leonardo Coli")
MATRICULA = os.environ.get("MATRICULA", "202501936")

# --- Secao 3: base individual -----------------------------------------------
# Matrícula 202501936 -> ...9 3 6 -> d1 (penúltimo) = 3, d2 (último) = 6
D1 = int(os.environ.get("D1", "3"))
D2 = int(os.environ.get("D2", "6"))

A_TRUE = 1.0 + 0.2 * D1           # intercepto verdadeiro -> 1.6   (eq. 2)
B_TRUE = -1.0 + 0.3 * D2          # inclinação verdadeira -> 0.8   (eq. 3)
SIGMA = 0.2 + 0.05 * (D1 + D2)    # desvio-padrão do ruído -> 0.65 (eq. 4)
SEED = 1000 + 10 * D1 + D2        # -> 1036

N_PONTOS = 100
X_MIN, X_MAX = -3.0, 3.0

# --- Hiperparâmetros --------------------------------------------------------
# Início longe do ótimo (1.6, 0.8) de propósito: senão o Exp.1 não mostra trajetória.
# J é convexa, então o ponto de partida muda o caminho, não o destino.
THETA_INICIAL = (0.0, 0.0)

EPOCAS_SNAPSHOT = (0, 10, 100, 1000, 5000)          # secao 5.1
TAXAS_APRENDIZAGEM = (0.9, 0.1, 0.01, 0.001, 0.0001)  # secao 5.2 (eq. 9)
MAX_EPOCAS = 5000

EPSILONS = (1e-6, 1e-8)                              # secao 5.5
MAX_EPOCAS_CRITERIO_PARADA = 200_000                 # teto alto: quem manda é o epsilon

TAMANHOS_BENCHMARK = (100, 10_000, 100_000)          # secao 7
REPETICOES_BENCHMARK = 9                             # mediana de 9: estável sem ficar lento

# --- Saídas -----------------------------------------------------------------
DIR_SAIDA = os.environ.get("DIR_SAIDA", "outputs")
FORMATOS_FIGURA = ("svg", "pdf", "png")   # svg/pdf = vetorial para o relatório
DPI_PNG = 150


def resumo_base() -> dict:
    """Descrição da base gerada -- item obrigatório do relatório (secao 8)."""
    return {
        "aluno": ALUNO,
        "matricula": MATRICULA,
        "d1_penultimo_digito": D1,
        "d2_ultimo_digito": D2,
        "a_true_intercepto": A_TRUE,
        "b_true_inclinacao": B_TRUE,
        "sigma_ruido": SIGMA,
        "seed": SEED,
        "n_pontos": N_PONTOS,
        "intervalo_x": [X_MIN, X_MAX],
    }
