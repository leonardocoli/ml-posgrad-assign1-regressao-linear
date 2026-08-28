# Preparação para a entrevista oral (secao 9)

São ~5 minutos. As oito perguntas abaixo são as literalmente listadas no
enunciado. Tente responder **antes** de ler a resposta, apontando a linha do
código.

---

### 1. Explicar o papel da função de custo

**Código:** `src/regressao.py::J`

`J(θ)` mede o quanto a reta proposta erra, em média, ao longo de toda a base:
a média dos quadrados das distâncias verticais entre cada ponto e a reta.

Ela transforma "achar uma boa reta" — que é vago — em "minimizar esta função" —
que é um problema de otimização com solução bem definida. Sem uma função de
custo, não há o que otimizar.

Elevar ao quadrado penaliza erros grandes desproporcionalmente e torna `J`
diferenciável em toda parte (o valor absoluto não seria). O `1/2` é conveniência
para a derivada; o `1/m` deixa o custo independente do tamanho da base.

---

### 2. Explicar o cálculo do gradiente

**Código:** `src/regressao.py::gradient` | **Dedução:** `docs/01_deducao_gradiente.md`

`∂J/∂θⱼ = (1/m) Σᵢ (h(x⁽ⁱ⁾) − y⁽ⁱ⁾)·xⱼ⁽ⁱ⁾`

Sai da regra da cadeia aplicada a `(h − y)²`: o 2 desce do expoente e cancela com
o 1/2; sobra `(h − y)` vezes a derivada de `h` em relação a θⱼ, que é `xⱼ`.

Para θ₀, `x₀ = 1` (é o coeficiente constante); para θ₁, `x₁ = x`. Por isso a
mesma linha de código serve aos dois, mudando só o fator.

Interpretação: o gradiente é a média dos erros, **ponderada** pela entrada. Um
ponto com `x` grande e erro grande puxa muito mais a inclinação.

---

### 3. Mostrar no código onde os parâmetros são atualizados

**Código:** `src/regressao.py::train_gradient_descent`, dentro do `while True`:

```python
theta = (theta[0] + sinal * alpha * g0,
         theta[1] + sinal * alpha * g1)
```

Aponte que `sinal = -1.0` (descenso) e que os dois componentes são escritos numa
única atribuição — **atualização simultânea**. `g0` e `g1` vieram da mesma chamada
`passo_fn(theta, ...)`, logo foram avaliados no mesmo θ.

---

### 4. Interpretar um gráfico de convergência

**Figura:** `outputs/figuras/exp2_custo_todas_taxas.svg`

Eixo x: épocas. Eixo y: `J(θ)` em escala **logarítmica** — sem log, a única coisa
visível seria a queda inicial.

O que ler:
- **Decrescente e estabilizando** num patamar → convergiu. O patamar é `J*`, não
  zero.
- **Crescente** → α acima do limite de estabilidade (a curva de α = 0.9).
- **Decrescente mas ainda em queda no fim** → convergindo, lento demais para o
  orçamento de épocas (α = 0.0001).

**Armadilha — o gráfico de `J` NÃO mostra oscilação, e não pode mostrar.** `J` é
quadrática no erro: mesmo que θ₁ salte de um lado ao outro do mínimo, `J` cresce
monotonicamente. Se alguém disser "α = 0.9 oscilou" apontando para essa curva,
está lendo errado. A evidência da oscilação está na próxima pergunta.

A linha pontilhada horizontal marca `J*` — o mínimo alcançável, calculado
independentemente pela equação normal.

---

### 5. Justificar o efeito da taxa de aprendizagem

**Teoria:** `docs/04_teoria_convergencia.md` | **Dados:** Exp. 2

α é o tamanho do passo. O erro evolui como `e_{t+1} = (I − αH)e_t`, então cada
componente é multiplicado por `(1 − αλₖ)` por época. Encolhe só se
`|1 − αλₖ| < 1`, ou seja `α < 2/λ_max`.

Nesta base, `λ_max = 3.06` → **α_crit = 0.653**.

- α = 0.9 → fator 1.755 por época → diverge (confirmado).
- α = 0.1 → fator 0.694 → converge em 42 épocas.
- α = 0.0001 → fator 0.99969 → precisaria de dezenas de milhares de épocas.

Melhor entre os cinco: **α = 0.1**. (O ótimo teórico seria 0.49, mas não está na
lista do enunciado.)

#### "α = 0.9 divergiu ou oscilou?" — as duas coisas, e dá para provar

O fator é `1 − 0.9·3.0606 = −1.7545`. **Módulo maior que 1** → diverge. **Sinal
negativo** → o erro troca de lado a cada época, ou seja, oscila. São duas
propriedades do mesmo número.

A evidência está em `outputs/tabelas/exp2_oscilacao_alpha09.csv` — não no gráfico
de `J`, que é cego para isso:

| Época | θ₀ | θ₁ | θ₁ − θ₁* | razão |
|---|---|---|---|---|
| 0 | 0,0000 | 0,0000 | −0,7765 | — |
| 1 | 1,5353 | 2,1390 | +1,3625 | −1,7545 |
| 2 | 1,6888 | −1,6140 | −2,3905 | −1,7545 |
| 3 | 1,7042 | 4,9707 | +4,1942 | −1,7545 |
| 4 | 1,7057 | −6,5824 | −7,3589 | −1,7545 |
| 5 | 1,7059 | 13,6881 | +12,9116 | −1,7545 |
| 6 | 1,7059 | −21,8774 | −22,6540 | −1,7545 |
| 7 | 1,7059 | 40,5239 | +39,7474 | −1,7545 |

Duas leituras, e a segunda é a mais forte:

1. A razão entre erros consecutivos é **−1.7545 em todas as épocas** — o fator
   `1 − αλ_max` previsto, medido direto, sem ajuste.
2. **Só uma componente diverge.** Na direção de θ₀ o fator é `1 − 0.9·1.0 = 0.1`,
   que contrai: θ₀ estaciona em 1,7059 na época 5 e fica lá enquanto θ₁ explode.
   O mesmo α, no mesmo treino, converge numa direção e diverge na outra.

**A conclusão que vale a nota:** estabilidade não é propriedade do passo, é
propriedade de cada autovalor da Hessiana. `α_crit = 2/λ_max` é justamente o
ponto em que a *pior* direção deixa de contrair.

Travado em teste: `tests/test_convergencia.py::test_alpha_09_oscila_nao_apenas_diverge`
e `::test_alpha_09_theta0_converge_enquanto_theta1_explode`.

---

### 6. Explicar por que o custo não chega necessariamente a zero

Os dados foram gerados com ruído: `y⁽ⁱ⁾ = f_true(x⁽ⁱ⁾) + ε⁽ⁱ⁾`, `ε ~ N(0, σ²)`.

Nenhuma **reta** consegue passar por pontos que não são colineares. Mesmo com
θ = (a, b) exatos, sobra `J = (1/2m)Σεᵢ²`, que tende a `σ²/2`.

Com σ = 0.65: piso teórico **0.207**; observado **0.244**.

Se perguntarem "então sua previsão errou 18%?", responda com número:
`sd(J*) = (σ²/2m)·√(2(m−2)) = 0.0296`, então a diferença é de **1.25
desvios-padrão** — flutuação amostral normal para m = 100
(`outputs/tabelas/exp1_piso_de_custo.csv`).

**Evidência visual:** `outputs/figuras/exp1_residuos.svg` mostra os resíduos sem
estrutura restante e com distribuição compatível com `N(0, σ²)` — não há mais
sinal para o modelo extrair.

Se `J` chegasse a zero, seria sinal de sobreajuste: o modelo teria decorado o
ruído.

---

### 7. Explicar o efeito da normalização dos dados

**Dados:** Exp. 4 | **Teoria:** `docs/04_teoria_convergencia.md`

`x_norm = (x − μ)/s` deixa a entrada com média 0 e variância 1. A Hessiana
`H = (1/m)XᵀX` vira a identidade.

| | sem | com |
|---|---|---|
| κ (condicionamento) | 3.06 | **1.00** |
| α_crit | 0.653 | **2.0** |

Consequências medidas:
- **α = 0.9, que divergia, passa a convergir — em 2 épocas.**
- **Para todo α que já era estável, a velocidade NÃO melhorou** — piorou de 3 a
  6% (42→44, 433→457, 4345→4591 épocas).

Esse segundo ponto é contraintuitivo e é o que mais rende na entrevista. A taxa
de convergência assintótica é `max_k |1 − αλ_k|`:

| α | sem normalização | com normalização |
|---|---|---|
| 0.9 | **1.7545 → diverge** | **0.1000** |
| 0.1 | 0.9000 | 0.9000 |
| 0.01 | 0.9900 | 0.9900 |
| 0.001 | 0.9990 | 0.9990 |

**São idênticas.** O motivo: `λ_min = 1` nos dois casos. Como `x̄ = 0`, a Hessiana
já é diagonal, e a direção de θ₀ não é afetada por reescalar `x`. Para α pequeno,
quem manda na velocidade é o menor autovalor — que não mudou.

Então, nesta base, **normalizar não acelerou nada: apenas elevou o teto de α**
(de 0.653 para 2.0), o que resgatou α = 0.9. A leve piora nos outros α é
transitória: sem normalizar, a componente de θ₁ decai a 0.694 por época (mais
rápido que os 0.9 de θ₀) e para de contribuir para `J` mais cedo; normalizada,
decai a 0.9 e demora um pouco mais.

*Por que a escala afeta o GD em geral:* o gradiente aponta na direção de maior
descida **local**, não para o mínimo. Se as curvas de nível de `J` são elipses
alongadas (κ grande), essa direção aponta para a parede do vale e o método
ziguezagueia — visível em `outputs/figuras/exp4_curvas_de_nivel.svg`. O passo
fica limitado pela direção mais íngreme, mesmo que as outras suportassem passos
maiores.

**Por que aqui o ganho foi pequeno:** κ = 3.06 é um problema *já bem
condicionado*. A normalização é decisiva quando os atributos têm escalas muito
diferentes (κ na casa das centenas ou milhares) — o caso multivariável dos
slides, com área em m² e número de quartos. Com uma variável só, em `[-3, 3]`,
havia pouco a ganhar.

**Atenção:** θ treinado no espaço normalizado precisa ser convertido de volta
antes de comparar com `a` e `b` (`src/normalizacao.py::desnormalizar_theta`).

---

### 8. Modificar pequenos trechos do código durante a entrevista

Treine estas cinco, cronometrando:

| Pedido | Onde | O que fazer |
|---|---|---|
| "inverta o sinal da atualização" | `regressao.py::train_gradient_descent` | `sinal = -1.0` → `+1.0`, ou passar `descendente=False` |
| "mude a taxa de aprendizagem" | `config.py::TAXAS_APRENDIZAGEM` ou o `ALPHA` do experimento | rodar `python main.py --experimentos 2` |
| "rode só um experimento" | terminal | `python main.py --experimentos 4` |
| "troque a inicialização de θ" | `config.py::THETA_INICIAL` | mostrar que converge ao mesmo lugar (J é convexa) |
| "adicione um termo quadrático" | `h` e `gradient` | `h = θ₀ + θ₁x + θ₂x²`; em `gradient`, `x_i` vira `1, x, x²`; θ ganha um terceiro componente |

---

## Perguntas que podem vir fora da lista

**"Por que 'batch' gradient descent?"**
Cada atualização usa **todos** os m exemplos — uma passada completa é uma
*época*. A alternativa é SGD/minibatch (slides 42–43), que usa um subconjunto por
passo: mais rápido por passo e mais ruidoso. Com m = 100, batch é trivialmente
barato.

**"Por que não usar a equação normal e pular o GD?"**
Aqui poderia. Com n = 1 variável, `(XᵀX)⁻¹` é uma matriz 2×2. O GD ganha quando
n é grande (a inversão é O(n³)) ou quando o modelo não é linear — o que é o caso
de redes neurais. O exercício usa o caso linear justamente porque a resposta
exata é conhecida e serve de verificação.

**"O que acontece se dois atributos forem linearmente dependentes?"**
`XᵀX` fica singular e a equação normal falha (slides 67–68). O GD ainda "roda",
mas converge para um ponto de um conjunto infinito de soluções equivalentes.

**"Seu θ̂₀ deu 1.706 e o verdadeiro é 1.6. Não está errado?"**
Não. `EP(θ₀) = σ/√m = 0.065`, então o erro observado é 1.63 erros padrão — dentro
do esperado para uma amostra de 100 pontos com σ = 0.65. Prova de que não é falha
do treino: a equação normal dá **exatamente** o mesmo θ̂ (diferença ~1e-16). O GD
achou o melhor θ possível *para estes dados*; a diferença para `a` e `b` é ruído
amostral, não erro de otimização.
