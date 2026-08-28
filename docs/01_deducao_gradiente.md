# Dedução do gradiente, passo a passo

Reproduz as equações 1–5 de `01.b_treinamento.pdf`. Saber refazer isto no quadro
é o item mais provável de cair na entrevista.

## Ponto de partida

Hipótese (eq. 1 do enunciado):

$$h_\theta(x) = \theta_0 + \theta_1 x$$

Custo (eq. 7 do enunciado):

$$J(\theta) = \frac{1}{2m} \sum_{i=1}^{m} \left( h_\theta(x^{(i)}) - y^{(i)} \right)^2$$

## Derivando para UM exemplo

Trabalhe primeiro com um único par $(x, y)$, sem o somatório e sem o $1/m$:

$$
\begin{aligned}
\frac{\partial}{\partial \theta_j} J
  &= \frac{\partial}{\partial \theta_j} \; \frac{1}{2}\left( h_\theta(x) - y \right)^2 \\[4pt]
  &= 2 \cdot \frac{1}{2} \left( h_\theta(x) - y \right) \cdot
     \frac{\partial}{\partial \theta_j}\left( h_\theta(x) - y \right)
     &&\text{(regra da cadeia)} \\[4pt]
  &= \left( h_\theta(x) - y \right) \cdot
     \frac{\partial}{\partial \theta_j}\left( h_\theta(x) - y \right)
     &&\textbf{(o 2 cancela com o 1/2)} \\[4pt]
  &= \left( h_\theta(x) - y \right) \cdot
     \frac{\partial}{\partial \theta_j}\left( \sum_{i=0}^{n} \theta_i x_i - y \right) \\[4pt]
  &= \left( h_\theta(x) - y \right)\, x_j
     &&\text{(só o termo } j \text{ sobrevive)}
\end{aligned}
$$

**É aqui que o `1/2` da função de custo se paga.** Ele não tem significado
estatístico; existe só para cancelar o 2 que desce do expoente e deixar a
derivada limpa. Sem ele, todo gradiente carregaria um fator 2 — o que só mudaria
a escala efetiva de α, mas sujaria a fórmula.

## Voltando ao conjunto todo

Somando sobre os $m$ exemplos e dividindo por $m$:

$$\frac{\partial J}{\partial \theta_j}
  = \frac{1}{m} \sum_{i=1}^{m} \left( h_\theta(x^{(i)}) - y^{(i)} \right) x_j^{(i)}$$

Com a convenção $x_0 = 1$ (o "atributo constante" que multiplica o intercepto):

$$
\frac{\partial J}{\partial \theta_0} = \frac{1}{m} \sum_i \left( h_\theta(x^{(i)}) - y^{(i)} \right)
\qquad
\frac{\partial J}{\partial \theta_1} = \frac{1}{m} \sum_i \left( h_\theta(x^{(i)}) - y^{(i)} \right) x^{(i)}
$$

**As duas fórmulas são a mesma.** A diferença é só o fator que sobra: $x_0 = 1$
para o intercepto, $x_1 = x$ para a inclinação. É exatamente assim que
`gradient(i, theta, xs, ys)` está escrita — uma linha `x_i = 1.0 if i == 0 else xs[k]`
em vez de dois blocos duplicados.

## Atualização

$$\theta_j \leftarrow \theta_j - \alpha \frac{\partial J}{\partial \theta_j}, \quad j \in \{0, 1\}$$

Dois pontos que valem nota:

- **Sinal negativo.** O gradiente aponta para onde `J` cresce; queremos o
  contrário. Trocar por `+` é ascensão do gradiente (é o erro da secao 6).
- **Simultaneidade.** $\partial J/\partial\theta_0$ e $\partial J/\partial\theta_1$
  têm de ser calculados no **mesmo** $\theta$. Atualizar $\theta_0$ antes de
  calcular o gradiente de $\theta_1$ produz um vetor que não é o gradiente de `J`
  em ponto nenhum.

## Conferência numérica

A dedução acima está verificada em `tests/test_gradiente.py` por diferença
finita central:

$$\frac{\partial J}{\partial \theta_j} \approx \frac{J(\theta + \delta e_j) - J(\theta - \delta e_j)}{2\delta}$$

Se a derivada estivesse errada, o treinamento ainda "funcionaria" — convergiria
suavemente para o lugar errado, sem erro nenhum no terminal. Por isso este é o
primeiro teste do projeto.
