# Assignment 1 — Regressão Linear com Descenso do Gradiente

Primeira atividade avaliativa da disciplina de Machine Learning (pós-graduação).

Regressão linear univariada implementada do zero — sem bibliotecas de regressão
prontas no treinamento — com descenso do gradiente em lote, análise do efeito da
taxa de aprendizagem, da normalização e do critério de parada.

**Aluno:** Leonardo Coli — **Matrícula:** 202501936
**Disciplina:** Aprendizado Supervisionado / Machine Learning — UFSC / DAS
**Professor:** Eric Aislan Antonelo

---

## Como executar

Requisito único: Docker.

```bash
docker compose build
docker compose run --rm entrega
```

Isso roda a suíte de testes e, em seguida, todos os experimentos. Leva cerca de
1 minuto. Todos os artefatos aparecem em `outputs/`.

<details>
<summary>Sem Docker</summary>

```bash
pip install -r requirements.txt
pytest && python main.py
```
</details>

### Comandos adicionais

| Comando | O que faz |
|---|---|
| `docker compose run --rm testes` | só a suíte de testes, em modo verboso |
| `docker compose run --rm entrega python main.py --experimentos 2,4` | roda experimentos específicos |
| `docker compose up lab` | JupyterLab em http://localhost:8888 (exploração) |

---

## Base de dados individual (secao 3 do enunciado)

Gerada a partir dos dois últimos dígitos da matrícula **202501936**:
`d1 = 3` (penúltimo), `d2 = 6` (último).

| Parâmetro | Fórmula | Valor |
|---|---|---|
| `a` (intercepto verdadeiro) | `1.0 + 0.2·d1` | **1.60** |
| `b` (inclinação verdadeira) | `-1.0 + 0.3·d2` | **0.80** |
| `sigma` (desvio do ruído) | `0.2 + 0.05·(d1+d2)` | **0.65** |
| seed | `1000 + 10·d1 + d2` | **1036** |

`f_true(x) = 1.60 + 0.80x`, com `y⁽ⁱ⁾ = f_true(x⁽ⁱ⁾) + ε⁽ⁱ⁾`, `ε ~ N(0, 0.65²)`,
sobre 100 pontos uniformemente espaçados em `[-3, 3]`.

Para regenerar com outros dígitos: `D1=0 D2=0 python main.py`.

---

## O que é gerado em `outputs/`

```
outputs/
├── figuras/          11 figuras, cada uma em .svg, .pdf (vetorial) e .png
├── tabelas/          uma .csv por tabela do relatório
├── resultados.json   todos os números do projeto, estruturados
└── RESULTADOS.md     as mesmas tabelas em Markdown
```

---

## Onde está cada coisa

| Requisito do enunciado | Arquivo |
|---|---|
| §4 — `h`, `J`, `gradient`, `train_gradient_descent`, `print_modelo` | [src/regressao.py](src/regressao.py) |
| §3 — geração da base | [src/dataset.py](src/dataset.py) |
| §5.1 — visualização do treinamento | [experimentos/exp1_visualizacao.py](experimentos/exp1_visualizacao.py) |
| §5.2 — taxa de aprendizagem | [experimentos/exp2_taxa_aprendizagem.py](experimentos/exp2_taxa_aprendizagem.py) |
| §5.3 — comparação com os verdadeiros | [experimentos/exp3_parametros.py](experimentos/exp3_parametros.py) |
| §5.4 — normalização | [experimentos/exp4_normalizacao.py](experimentos/exp4_normalizacao.py) |
| §5.5 — critério de parada | [experimentos/exp5_criterio_parada.py](experimentos/exp5_criterio_parada.py) |
| §6 — diagnóstico de erro | [experimentos/exp6_diagnostico.py](experimentos/exp6_diagnostico.py) |
| §7 — laço vs. vetorizado | [experimentos/exp7_benchmark.py](experimentos/exp7_benchmark.py) |

**Sobre a restrição do enunciado:** nenhuma função pronta de regressão é usada no
treinamento. O que existe em [src/analitico.py](src/analitico.py) é a equação
normal implementada à mão, usada apenas para *verificar* que o descenso do
gradiente convergiu para o mínimo correto.

---

## Documentação de estudo

| Arquivo | Conteúdo |
|---|---|
| [docs/00_mapa_conceitual.md](docs/00_mapa_conceitual.md) | o caminho hipótese → custo → gradiente → convergência |
| [docs/01_deducao_gradiente.md](docs/01_deducao_gradiente.md) | a derivada de `J`, passo a passo |
| [docs/02_por_que_cada_escolha.md](docs/02_por_que_cada_escolha.md) | justificativa de cada decisão de implementação |
| [docs/03_entrevista_oral.md](docs/03_entrevista_oral.md) | as 8 perguntas da §9, com respostas e ponteiros |
| [docs/04_teoria_convergencia.md](docs/04_teoria_convergencia.md) | de onde vem `α_crit = 2/λ_max` e o efeito do condicionamento |

---

## Testes

`pytest` roda 35 testes. Os principais:

- **gradient checking** — a derivada analítica confere com a diferença finita central;
- **laço ≡ vetorizado** — trajetória de custo idêntica até 1e-10;
- **GD ≡ equação normal** — dois métodos independentes, mesma resposta (~1e-16);
- **previsões teóricas** — `α_crit ≈ 0.653`, `κ: 3.06 → 1.00` ao normalizar,
  α = 0.9 diverge sem normalização e converge com ela.
