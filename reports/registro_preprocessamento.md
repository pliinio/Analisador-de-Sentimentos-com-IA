# Registro de pré-processamento

## Objetivo
Padronizar os textos das avaliações para utilização
nos algoritmos de classificação de sentimentos.

## Técnicas aplicadas
- Conversão para letras minúsculas.
- Remoção de URLs.
- Remoção de pontuação e caracteres especiais.
- Normalização de espaços em branco.
- Preservação de acentos, números e palavras de negação.
- Remoção de textos vazios após a limpeza.
- Identificação e remoção de textos normalizados
  com sentimentos conflitantes.
- Remoção de duplicatas após a normalização.

## Técnicas não aplicadas
- Remoção de stopwords.
- Stemming.
- Lematização.


## Resultado do pré-processamento
Quantidade inicial: 20.000 avaliações.

- Textos vazios após limpeza: 15.
- Textos normalizados com sentimentos conflitantes: 2.
- Duplicatas removidas após normalização: 15.
- Quantidade final: 19.966 avaliações.

### Distribuição final
| Sentimento | Quantidade | Percentual |
|------------|-----------:|-----------:|
| Positivo   | 12.323     | 61,72%     |
| Negativo   | 5.144      | 25,76%     |
| Neutro     | 2.499      | 12,52%     |

### Considerações
O pré-processamento preservou aproximadamente
99,83% dos registros da amostra inicial.

Foram preservados acentos, números e palavras de
negação, como "não", "nunca" e "jamais".

Não foram aplicadas técnicas de remoção de stopwords,
stemming ou lematização.
