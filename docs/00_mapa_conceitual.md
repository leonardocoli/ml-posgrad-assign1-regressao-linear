# Mapa conceitual — do modelo à convergência

O caminho inteiro do exercício, com o material da aula de um lado e o arquivo de
código do outro.

```
        (1) HIPÓTESE                 (2) CUSTO                (3) GRADIENTE
   h_θ(x) = θ₀ + θ₁x    →    J(θ) = (1/2m) Σ (h-y)²   →   ∂J/∂θᵢ = (1/m) Σ (h-y)·xᵢ
   "que reta eu proponho"     "quão ruim ela é"          "para que lado melhora"
            │                         │                          │
            └─────────────────────────┴──────────────┬───────────┘
                                                     ▼
                                        (4) ATUALIZAÇÃO (simultânea)
                                        θᵢ ← θᵢ − α · ∂J/∂θᵢ
                                                     │
                                                     ▼
                                        (5) REPETE ATÉ CONVERGIR
                                        épocas / |J_t − J_{t−1}| < ε
```

| Etapa | Onde está na aula | Onde está no código |
|---|---|---|
| 1. Hipótese | `01.a` §"Representação de Modelo"; slides 7–9 | `src/regressao.py::h` |
| 2. Função de custo | `01.a` §"Função de Custo" (eq. 1); slides 10–20 | `src/regressao.py::J` |
| 3. Gradiente | `01.b` eqs. 1–5 | `src/regressao.py::gradient` |
| 4. Atualização simultânea | `01.b` §"Correto: atualização simultânea" | `src/regressao.py::train_gradient_descent` |
| 5. Convergência / taxa α | `01.b` §"Entendendo Descenso do Gradiente"; slides 26–29 | `experimentos/exp2_*` |
| Batch GD (época) | `01.b` §"batch gradient descent"; slide 42 | o laço de épocas em `train_gradient_descent` |
| Feature scaling | slides 49–50 | `src/normalizacao.py`, `experimentos/exp4_*` |
| Equação normal | slides 61–68 | `src/analitico.py::equacao_normal` |

## As cinco ideias que sustentam tudo

1. **Aprender é otimizar.** Não existe fórmula mágica: escolhemos uma métrica de
   erro (`J`) e procuramos o `θ` que a minimiza.

2. **O gradiente é a bússola.** `∂J/∂θ` aponta para onde `J` mais cresce. Andar
   no sentido oposto reduz o erro — daí o sinal de menos (secao 6 do enunciado).

3. **`α` é o tamanho do passo, e existe um limite físico para ele.** Grande
   demais, o método passa do ponto e diverge; pequeno demais, demora. O limite
   não é empírico: é `α < 2/λ_max` (ver `04_teoria_convergencia.md`).

4. **A escala dos dados é parte do problema de otimização.** Normalizar não muda
   o mínimo, muda o formato do vale que leva até ele.

5. **O custo não vai a zero, e isso é correto.** Os dados têm ruído
   `ε ~ N(0, σ²)` que nenhum modelo pode explicar. O piso é `J* ≈ σ²/2`.

## Ordem sugerida de leitura

1. Este arquivo.
2. `01_deducao_gradiente.md` — a matemática, passo a passo.
3. `src/regressao.py` — o código, comparando com a dedução.
4. `04_teoria_convergencia.md` — por que α tem limite e por que normalizar ajuda.
5. `02_por_que_cada_escolha.md` — as decisões de implementação.
6. `03_entrevista_oral.md` — auto-avaliação.
