
# Registro do Corpus

## Identificação
- Nome: B2W-Reviews01
- Origem: https://github.com/americanas-tech/b2w-reviews01
- Responsável pela disponibilização: B2W Digital
- Idioma: Português
- Período de coleta: Janeiro a maio de 2018
- Formato: CSV

## Licença
- Creative Commons Attribution-NonCommercial-ShareAlike 4.0 (CC BY-NC-SA 4.0)
- Atribuição à B2W Digital.

## Campos utilizados
- review_text: texto da avaliação.
- overall_rating: nota atribuída pelo consumidor.

## Regra de classificação
- Notas 1 e 2: negativo.
- Nota 3: neutro.
- Notas 4 e 5: positivo.

## Preparação dos dados
- Quantidade original de registros: PREENCHER
- Quantidade de registros com texto ausente: PREENCHER
- Quantidade de registros com nota ausente: PREENCHER
- Quantidade de registros duplicados: PREENCHER
- Tamanho da amostra utilizada: A DEFINIR

## Observações e limitações
A nota atribuída pelo consumidor é uma aproximação do sentimento
expresso no texto e pode não representar perfeitamente sua opinião.

## Resultados da inspeção inicial
- Registros originais: 132.373
- Textos ausentes/vazios: 3.275
- Notas ausentes: 0
- Registros com texto válido: 129.098
- Linhas totalmente duplicadas: 955
- Repetições de texto + nota: 5.575

### Distribuição após remoção de textos ausentes
| Sentimento | Quantidade | Percentual |
|------------|------------|------------|
| Positivo   | 79.316     | 61,44%     |
| Negativo   | 33.772     | 26,16%     |
| Neutro     | 16.010     | 12,40%     |

### Amostra planejada
20.000 avaliações, com amostragem estratificada.


## Tratamento de duplicatas
A investigação identificou 2.374 textos repetidos após a
remoção de avaliações sem texto.

Foram encontrados 69 textos distintos associados a notas
diferentes. Esses grupos foram removidos para evitar
inconsistências nos rótulos.

Para os textos repetidos com notas consistentes, foi
mantida apenas uma ocorrência.

## Amostragem
Foi selecionada uma amostra estratificada de 20.000
avaliações, utilizando random_state=42 para permitir
reprodutibilidade.

A amostra preserva aproximadamente a proporção das
classes de sentimento encontradas na base válida.
