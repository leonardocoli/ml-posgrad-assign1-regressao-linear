"""Escrita dos artefatos numéricos: CSV, JSON e tabelas Markdown."""

from __future__ import annotations

import csv
import json
import os
from typing import Any, Sequence

import numpy as np

import config

# Acumulador global: cada experimento deposita seus números aqui e o main.py
# grava tudo de uma vez em resultados.json.
RESULTADOS: dict[str, Any] = {}
TABELAS_MD: list[tuple[str, str]] = []   # (título, tabela em markdown)


def _json_safe(obj):
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, dict):
        return {str(k): _json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json_safe(v) for v in obj]
    if isinstance(obj, float) and not np.isfinite(obj):
        return None       # inf/nan não são JSON válido
    return obj


def registrar(chave: str, valor: Any) -> None:
    RESULTADOS[chave] = _json_safe(valor)


def salvar_csv(nome: str, cabecalho: Sequence[str], linhas: Sequence[Sequence]) -> str:
    destino = os.path.join(config.DIR_SAIDA, "tabelas")
    os.makedirs(destino, exist_ok=True)
    caminho = os.path.join(destino, f"{nome}.csv")
    with open(caminho, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(cabecalho)
        w.writerows(linhas)
    return caminho


def _fmt(v) -> str:
    if isinstance(v, float):
        if not np.isfinite(v):
            return "diverge"
        if v != 0 and (abs(v) < 1e-3 or abs(v) >= 1e5):
            return f"{v:.3e}"
        return f"{v:.6g}"
    return str(v)


def _md_seguro(texto: str) -> str:
    """Pipes literais quebram a tabela Markdown -- escapa (ex.: |a - theta_0|)."""
    return str(texto).replace("|", r"\|")


def tabela_markdown(titulo: str, cabecalho: Sequence[str], linhas: Sequence[Sequence]) -> str:
    linhas_md = ["| " + " | ".join(_md_seguro(c) for c in cabecalho) + " |",
                 "|" + "|".join(["---"] * len(cabecalho)) + "|"]
    for linha in linhas:
        linhas_md.append("| " + " | ".join(_md_seguro(_fmt(v)) for v in linha) + " |")
    md = "\n".join(linhas_md)
    TABELAS_MD.append((titulo, md))
    return md


def emitir(nome: str, titulo: str, cabecalho: Sequence[str], linhas: Sequence[Sequence]) -> None:
    """Atalho: grava a tabela em CSV e registra a versão Markdown."""
    salvar_csv(nome, cabecalho, linhas)
    tabela_markdown(titulo, cabecalho, linhas)


def escrever_resultados_json() -> str:
    os.makedirs(config.DIR_SAIDA, exist_ok=True)
    caminho = os.path.join(config.DIR_SAIDA, "resultados.json")
    with open(caminho, "w", encoding="utf-8") as f:
        json.dump(_json_safe(RESULTADOS), f, indent=2, ensure_ascii=False)
    return caminho


def escrever_resultados_md() -> str:
    """RESULTADOS.md: só números e tabelas. A análise é escrita por você."""
    os.makedirs(config.DIR_SAIDA, exist_ok=True)
    caminho = os.path.join(config.DIR_SAIDA, "RESULTADOS.md")
    base = config.resumo_base()
    partes = [
        "# Resultados numéricos",
        "",
        f"**Aluno:** {base['aluno']} — **Matrícula:** {base['matricula']} "
        f"(d1={base['d1_penultimo_digito']}, d2={base['d2_ultimo_digito']})",
        "",
        f"**Base gerada:** `f_true(x) = {base['a_true_intercepto']:.2f} "
        f"{base['b_true_inclinacao']:+.2f}x`, ruído `N(0, {base['sigma_ruido']:.2f}²)`, "
        f"{base['n_pontos']} pontos em `[{base['intervalo_x'][0]:.0f}, "
        f"{base['intervalo_x'][1]:.0f}]`, seed `{base['seed']}`.",
        "",
        "> Este arquivo é gerado automaticamente e contém apenas resultados.",
        "> A interpretação e a discussão são responsabilidade do aluno.",
        "",
    ]
    for titulo, tabela in TABELAS_MD:
        partes += [f"## {titulo}", "", tabela, ""]
    with open(caminho, "w", encoding="utf-8") as f:
        f.write("\n".join(partes))
    return caminho
