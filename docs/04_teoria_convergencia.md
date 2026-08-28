# Por que α tem um limite, e por que normalizar ajuda

Este arquivo explica os dois resultados que o código confirma numericamente:
`α_crit = 0.653` e `κ: 3.06 → 1.00`.

## A função de custo é uma parábola (multidimensional)

Escreva `J` em forma matricial, com `X = [1, x]` e `θ = (θ₀, θ₁)`:

$$J(\theta) = \frac{1}{2m}\, \|X\theta - y\|^2$$

Derivando duas vezes:

$$\nabla J(\theta) = \frac{1}{m} X^\top (X\theta - y)
\qquad
H = \nabla^2 J = \frac{1}{m} X^\top X$$

**A Hessiana `H` é constante** — não depende de `θ`. É por isso que dá para
prever o comportamento do treinamento antes de rodá-lo.

Para a nossa base (`x` simétrico em `[-3, 3]`, então `x̄ = 0`):

$$H = \begin{bmatrix} 1 & \bar{x} \\ \bar{x} & \overline{x^2} \end{bmatrix}
    = \begin{bmatrix} 1 & 0 \\ 0 & 3.0606 \end{bmatrix}$$

Autovalores: `λ_min = 1`, `λ_max = 3.0606`.

> Detalhe que aparece nos resultados: como `x̄ = 0`, `H` é **diagonal**. Isso
> desacopla θ₀ de θ₁ — a dinâmica de θ₀ é idêntica com e sem normalização,
> como se vê na tabela do Experimento 4.

## De onde vem α_crit = 2/λ_max

Seja `θ*` o mínimo e `e_t = θ_t − θ*` o erro. Substituindo a atualização:

$$e_{t+1} = (I - \alpha H)\, e_t$$

Na base dos autovetores, cada componente evolui de forma independente:

$$e_{t+1}^{(k)} = (1 - \alpha \lambda_k)\, e_t^{(k)}$$

O erro só encolhe se $|1 - \alpha\lambda_k| < 1$ para **todo** k, o que dá:

$$0 < \alpha < \frac{2}{\lambda_{max}}$$

Para a nossa base: `α < 2/3.0606 = 0.6535`.

- `α = 0.9`: fator `|1 − 0.9·3.0606| = 1.755` na direção de maior curvatura.
  O erro é multiplicado por 1.755 **a cada época** → estouro. Confirmado no Exp. 2.
- `α = 0.1`: fator máximo `|1 − 0.1·3.0606| = 0.694`. Encolhe. Converge.

**O α ótimo** (que iguala os fatores das duas direções extremas) é
`2/(λ_min + λ_max) = 0.4925`. Note que α = 0.1 não é o ótimo teórico; é o melhor
entre os cinco valores que o enunciado obriga a testar.

## Número de condição e velocidade

$$\kappa = \frac{\lambda_{max}}{\lambda_{min}} = 3.06$$

Com o α ótimo, o fator de contração por época é
$\frac{\kappa - 1}{\kappa + 1} = 0.507$. Quanto maior `κ`, mais próximo de 1 esse
fator fica e mais lenta a convergência.

Geometricamente: `κ` é a razão entre os eixos das elipses de nível de `J`.
`κ = 1` → círculos, e o gradiente aponta direto para o centro. `κ` grande → vale
alongado, e o gradiente aponta para a parede do vale, não para o fundo — o método
ziguezagueia.

## O que a normalização faz

Com `x_norm = (x − x̄)/s`, a nova base tem média 0 e variância 1:

$$H_{norm} = \begin{bmatrix} 1 & 0 \\ 0 & 1 \end{bmatrix} = I$$

Portanto:

| | sem normalização | com normalização |
|---|---|---|
| λ_min | 1 | 1 |
| λ_max | 3.0606 | 1 |
| **κ** | **3.06** | **1.00** |
| **α_crit** | **0.653** | **2.0** |
| α ótimo | 0.4925 | 1.0 |

Duas consequências, ambas visíveis no Experimento 4:

1. **α = 0.9 deixa de divergir**, porque agora `0.9 < 2.0`.
2. Com `κ = 1` e `α = 1`, `(I − αH) = 0`: o método chega ao mínimo **em um único
   passo**. Nos resultados, α = 0.9 converge em 2 épocas.

Normalizar não muda o mínimo — muda o *condicionamento* do problema. É
pré-condicionamento, no vocabulário de otimização numérica.

### O que a normalização NÃO fez nesta base

Aqui vale a atenção, porque contraria a expectativa comum. A taxa de convergência
assintótica é `max_k |1 − αλ_k|`. Calculando-a nos dois cenários
(tabela `outputs/tabelas/exp4_taxas_de_convergencia.csv`):

| α | sem normalização | com normalização |
|---|---|---|
| 0.9 | 1.7545 → **diverge** | 0.1000 |
| 0.1 | 0.9000 | 0.9000 |
| 0.01 | 0.9900 | 0.9900 |
| 0.001 | 0.9990 | 0.9990 |

**Para todo α que já era estável, a taxa é exatamente a mesma.**

O motivo é que `λ_min = 1` nos dois casos. Reescalar `x` só mexe no autovalor da
direção de θ₁; a direção de θ₀ é imune, porque `x̄ = 0` deixa `H` diagonal e a
linha de θ₀ é `[1, 0]` independentemente da escala. E, para α pequeno, quem
domina a velocidade é `|1 − αλ_min|` — o **menor** autovalor, justamente o que
não mudou.

Ou seja: nesta base, normalizar **elevou o teto de α** (0.653 → 2.0), não a
velocidade a α fixo. Os dados medidos confirmam — as épocas até `J*` pioram de
3 a 6% com normalização (42→44, 433→457, 4345→4591), efeito transitório da
componente de θ₁, que sem normalizar decai mais rápido (0.694/época) do que
normalizada (0.9/época).

**Quando normalizar é decisivo:** quando os atributos têm escalas muito
diferentes e `κ` fica na casa das centenas ou milhares — o caso multivariável dos
slides (área em m² vs. número de quartos). Com uma variável só, num intervalo
simétrico e estreito como `[-3, 3]`, `κ = 3.06` já é quase ideal e sobra pouco a
ganhar.

## Por que J não chega a zero

Os dados foram gerados como `y = a + b·x + ε`, com `ε ~ N(0, σ²)`. Mesmo com
`θ = (a, b)` exato, sobra:

$$J = \frac{1}{2m}\sum \varepsilon_i^2 \;\xrightarrow{\;m\to\infty\;}\; \frac{\sigma^2}{2}$$

Com σ = 0.65: `σ²/2 = 0.211`. Corrigindo pelos 2 graus de liberdade gastos ao
estimar θ₀ e θ₁, `E[J*] = (σ²/2)(1 − 2/m) = 0.207`.

O valor observado é **J\* = 0.244**, 18% acima da previsão. Isso é esperado e dá
para quantificar: `RSS/σ²` segue uma qui-quadrado com `m−2` graus de liberdade,
logo

$$\mathrm{sd}(J^*) = \frac{\sigma^2}{2m}\sqrt{2(m-2)} = 0.0296$$

A diferença observada é `(0.244 − 0.207)/0.0296 =` **1.25 desvios-padrão** —
flutuação amostral comum, não erro. Tabela em
`outputs/tabelas/exp1_piso_de_custo.csv`.

O ponto que importa: J* é da ordem de σ²/2, não de zero, e nenhum ajuste de α ou
de número de épocas muda isso — só reduzir o ruído mudaria.

Um `J` que **chegasse** a zero seria sinal de sobreajuste: o modelo teria
decorado o ruído.
