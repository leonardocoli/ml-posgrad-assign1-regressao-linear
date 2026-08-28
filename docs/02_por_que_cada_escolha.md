# Por que cada decisão de código foi tomada

Toda escolha aqui é defensável na entrevista. Se você discordar de alguma,
mude — mas saiba justificar a sua.

## Assinaturas exatas do enunciado

`h`, `J`, `gradient`, `train_gradient_descent`, `print_modelo` estão em
`src/regressao.py` com os nomes e parâmetros pedidos na secao 4. Parâmetros
extras (`backend`, `epocas_snapshot`, `descendente`) vêm **depois** de
`epsilon=None` e são keyword-only com default — a chamada do enunciado continua
funcionando sem alteração.

## `gradient(i, ...)` indexa o *parâmetro*, não o exemplo

A docstring do enunciado diz "derivada parcial do custo em relação a `theta[i]`".
Então `i ∈ {0, 1}` é o índice de θ. O laço interno percorre os `m` exemplos.

Escrever `x_i = 1.0 if i == 0 else xs[k]` em vez de dois blocos separados torna
explícito que **é a mesma fórmula** — só muda o fator `x_i` que sobra da regra da
cadeia. Ver `01_deducao_gradiente.md`.

## Atualização simultânea

```python
theta = (theta[0] + sinal * alpha * g0,
         theta[1] + sinal * alpha * g1)
```

`g0` e `g1` foram medidos no mesmo `theta`, e a tupla nova é construída de uma
vez. Se fizéssemos `theta[0] = ...` e só então calculássemos `g1`, o gradiente de
θ₁ estaria sendo avaliado num ponto híbrido que não é θ_t nem θ_{t+1} — não é o
gradiente de `J` em lugar nenhum. `01.b_treinamento.pdf` marca isso
explicitamente como implementação errônea.

O uso de **tupla** (imutável) em vez de lista é intencional: torna impossível
atualizar um componente por acidente.

## `custo_e_gradiente` numa única varredura

`J`, `gradient(0, ...)` e `gradient(1, ...)` percorrem os mesmos `m` exemplos
calculando o mesmo `erro`. Chamá-las separadamente triplica o trabalho. O laço de
treino usa a versão fundida; as três funções separadas continuam existindo porque
são as pedidas pelo enunciado (e um teste garante que elas concordam).

## Guarda de não-finito

Com α = 0.9 o custo passa de 1e308 e vira `inf`, depois `nan`. Sem tratamento, o
Experimento 2 encheria o terminal de `RuntimeWarning` e o gráfico sairia vazio.
A escolha foi: envolver o laço em `np.errstate(over="ignore")`, detectar
`not np.isfinite(custo)`, marcar `divergiu=True` e parar.

**A divergência é um resultado do experimento, não um bug.** O código a registra
como dado (época do estouro, último J finito), que é o que a secao 5.2(b) pede.

## `epocas_snapshot`

O Experimento 1 precisa da reta em 0, 10, 100, 1000 e 5000 épocas. Guardar cópias
de θ durante o treino é mais barato e mais honesto que treinar cinco vezes com
`max_epochs` diferente — é literalmente a mesma trajetória.

## `backend="laco"` vs `"vetorizado"`

O algoritmo de treino é **um só**; o que muda é como os somatórios são
calculados. Isso permite:

- usar a versão com laço `for` onde a legibilidade importa (Exp. 1) — é a exigida
  pela secao 7(1);
- usar a vetorizada onde há muitos treinos (Exps. 2, 4, 5), sem esperar minutos;
- provar que são equivalentes (`tests/test_vetorizado.py` compara a trajetória de
  custo inteira, não só o resultado final).

## `epsilon` compara custos consecutivos, não gradiente

O enunciado (secao 5.5) define o critério como `|J_t − J_{t−1}| < ε`, então é isso
que está implementado. Vale saber a limitação: esse critério mede **progresso**,
não **proximidade do ótimo**. Como o progresso por época é proporcional a α, um α
pequeno pode disparar a parada ainda longe do mínimo. A tabela do Experimento 5
mostra exatamente isso: com ε = 1e-6, α = 0.001 para a 0.0316 de distância de θ*,
enquanto α = 0.1 para a 0.0028.

Um critério baseado em `‖∇J‖ < ε` não teria essa dependência de α.

## Desnormalizar θ antes de comparar

θ treinado em `x_norm` vive numa escala diferente. Comparar direto com `a` e `b`
seria comparar coisas distintas. A conversão está em
`src/normalizacao.py::desnormalizar_theta`:

```
t₀ + t₁·(x − μ)/s  =  (t₀ − t₁·μ/s)  +  (t₁/s)·x
```

Usamos desvio **populacional** (`ddof=0`), como nos slides ("zero mean and unit
variance").

## Equação normal como verificação

O enunciado proíbe usar regressão pronta (`LinearRegression`) **no treinamento
principal**. A equação normal `θ = (XᵀX)⁻¹Xᵀy` está implementada à mão em
`src/analitico.py`, aparece nos próprios slides como alternativa ao GD, e é usada
só para conferir. É o que permite afirmar "o GD convergiu" com evidência: a
diferença observada é ~1e-16, o limite do float64.

Usamos `np.linalg.solve(XᵀX, Xᵀy)` em vez de `inv(XᵀX) @ Xᵀy` — inverter
explicitamente é numericamente pior e desnecessário.

## Erros padrão teóricos

Sem eles, a resposta da secao 5.3 ("as diferenças são compatíveis com o ruído?")
seria opinião. Com `EP(θ₀) = σ/√m` e `EP(θ₁) = σ/√Σ(x−x̄)²`, vira medida: o erro
observado em θ₀ é 1.63 EP, o de θ₁ é 0.63 EP — ambos dentro de 2 EP, ou seja,
totalmente explicados pelo ruído.

## Como ler o benchmark da secao 7

Duas decisões de medição que mudam o número obtido:

1. **Cronometrar um lote de `k` chamadas e dividir por `k`.** Uma chamada isolada
   da versão vetorizada com m = 100 dura ~10 µs — a mesma ordem de grandeza do
   overhead do próprio relógio. `k` é calibrado para cada lote durar ~150 ms.
2. **Usar o mínimo entre as repetições, não a média.** Interferência do sistema
   operacional só pode *adicionar* tempo, nunca subtrair. O mínimo é a melhor
   estimativa do custo real.

Sem isso, a medição varia por um fator de 20 entre execuções — foi o que
aconteceu na primeira versão deste experimento.

Duas anomalias nos resultados que **não** são erro de medição e valem discussão
no relatório:

- **Em m = 100 o speedup é de apenas uma ordem de grandeza.** A versão
  vetorizada tem um custo fixo por chamada (dispatch do NumPy, alocação dos
  arrays temporários) que domina quando há pouco trabalho real. Vetorizar não
  compensa em base pequena.
- **m = 100.000 é mais lento *por ponto* que m = 10.000** (uma ordem de
  grandeza pior). 100.000 float64 = 800 KB por array; somando `xs`, `ys` e os
  temporários, o conjunto ultrapassa a cache L2 e o tempo passa a ser limitado
  pela banda de memória, não pela CPU. A versão com laço não mostra isso porque
  já custa ~700 ns/ponto — o gargalo dela é o interpretador, não a memória.

A conclusão da secao 7 é a vetorizada, com a ressalva de que o ganho depende do
regime: modesto em m pequeno, duas ordens de grandeza na faixa que cabe em cache.

> Os números absolutos deste experimento dependem da máquina. Cite sempre os
> valores que **a sua execução** produziu (`outputs/tabelas/exp7_benchmark.csv`),
> não os de uma execução anterior.

## Figuras em SVG + PDF + PNG

SVG e PDF são vetoriais: escalam sem borrar no relatório final. PNG é para olhar
rápido. O custo de gerar os três é irrelevante.

## `resultados.json` além dos CSVs

Os CSVs são as tabelas do relatório. O JSON carrega **tudo**, inclusive o que não
virou tabela (autovalores, épocas de estouro, θ intermediários), num formato que
uma ferramenta consegue ler sem reinterpretar gráfico.
