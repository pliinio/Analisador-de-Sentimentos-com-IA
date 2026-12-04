# Resultados dos experimentos

## Experimento 1 — Bag of Words + Naive Bayes

- Acurácia: 0.7962
- F1-score macro: 0.6208
- F1 negativo: 0.79
- F1 neutro: 0.20
- F1 positivo: 0.88

### Análise

O modelo apresentou desempenho geral de aproximadamente
79,62% de acurácia.

Entretanto, demonstrou dificuldade significativa na
identificação da classe neutra, com recall de 0,13.

Das 500 avaliações neutras presentes no conjunto de teste,
apenas 65 foram classificadas corretamente.

Observou-se uma tendência de classificação das avaliações
neutras como positivas, indicando dificuldade na distinção
entre essas categorias.

## Experimento 2 — TF-IDF + Naive Bayes

- Acurácia: 0.7754
- F1-score macro: 0.5346
- F1 negativo: 0.75
- F1 neutro: 0.00
- F1 positivo: 0.85

### Análise

O modelo apresentou acurácia de 77,54%, inferior
à obtida pelo experimento Bag of Words + Naive Bayes.

A principal limitação observada foi a incapacidade
de identificar corretamente a classe neutra.

Nenhuma das 500 avaliações neutras foi classificada
como neutra pelo modelo.

O classificador apresentou tendência de atribuir
as avaliações neutras às classes positiva e negativa.

### Comparação com o experimento 1

A representação TF-IDF não proporcionou melhoria
no desempenho do classificador Naive Bayes nesta
configuração experimental.

O Bag of Words apresentou melhores resultados
em acurácia e F1-score macro, além de conseguir
identificar parte das avaliações neutras.

## Experimento 3 — Bag of Words + Regressão Logística

- Acurácia: 0.7999
- F1-score macro: 0.6536
- F1 negativo: 0.80
- F1 neutro: 0.28
- F1 positivo: 0.88

### Análise

A combinação apresentou o melhor resultado geral
até o terceiro experimento.

O modelo obteve 79,99% de acurácia e F1 macro
de 0,6536.

Houve melhora na identificação da classe neutra,
com recall de 0,22, correspondente a 111 acertos
entre as 500 avaliações neutras.

Apesar da evolução, a classe neutra continua
apresentando desempenho inferior às demais.

## Experimento 4 — TF-IDF + Regressão Logística

- Acurácia: 0.8132
- F1-score macro: 0.6400
- F1 negativo: 0.82
- F1 neutro: 0.22
- F1 positivo: 0.88

### Análise

O modelo apresentou a maior acurácia entre os quatro
experimentos, alcançando 81,32%.

Entretanto, seu F1-score macro foi de 0,6400,
inferior ao obtido pelo modelo Bag of Words +
Regressão Logística.

A classe neutra continuou apresentando dificuldades
de classificação, com apenas 69 acertos entre
500 avaliações reais dessa categoria.

## Comparação geral

O modelo Bag of Words + Regressão Logística
apresentou o melhor F1-score macro (0,6536).

Já o modelo TF-IDF + Regressão Logística apresentou
a maior acurácia (0,8132).

Considerando a necessidade de reconhecer
adequadamente as três classes de sentimento,
o modelo Bag of Words + Regressão Logística
foi selecionado como melhor candidato preliminar.

### Experimento 5 — Bag of Words + Regressão Logística com balanceamento

**Objetivo:** investigar se o balanceamento das classes melhora o desempenho do classificador na identificação de avaliações neutras.

**Configuração:**
- Representação textual: Bag of Words.
- Vetorizador: CountVectorizer.
- Número máximo de características: 20.000.
- N-gramas: unigramas.
- Classificador: Regressão Logística.
- Parâmetro de balanceamento: `class_weight="balanced"`.
- Divisão dos dados: 80% treinamento e 20% teste, mantendo a mesma divisão dos experimentos anteriores.

**Resultados:**

| Métrica     | Resultado |
|-------------|----------:|
| Acurácia    | 76,44%    |
| F1 Macro    | 0,6668    |
| F1 Negativo | 0,80      |
| F1 Neutro   | 0,35      |
| F1 Positivo | 0,85      |

**Análise comparativa:**

Em comparação com a Regressão Logística sem balanceamento, o modelo apresentou aumento no F1 Macro, de 0,6536 para 0,6668. O F1 da classe neutra passou de 0,28 para 0,35, enquanto seu recall aumentou de 22,2% para 40,8%.

Por outro lado, a acurácia caiu de 79,99% para 76,44%, demonstrando que o aumento da capacidade de identificar avaliações neutras veio acompanhado de mais classificações incorretas nas demais classes.

**Conclusão:**

O balanceamento contribuiu para melhorar o equilíbrio do classificador entre as três categorias de sentimento, especialmente na identificação da classe neutra. Entretanto, não houve melhoria em todas as métricas. O resultado evidencia a existência de um compromisso entre a identificação das classes minoritárias e a acurácia geral do modelo.