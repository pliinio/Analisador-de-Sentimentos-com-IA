# Analisador de Sentimentos – B2W Reviews

Classificação de sentimento (negativo, neutro, positivo) em avaliações de produtos,
comparando Bag-of-Words e TF-IDF com Naive Bayes e Regressão Logística.

## Dataset

Este projeto usa o **B2W-Reviews01** (Americanas/B2W). Ele **não está incluído**
neste repositório. Para baixá-lo:

```bash
python baixar_dados.py
```

Ou manualmente: baixe o arquivo em
https://github.com/americanas-tech/b2w-reviews01 e salve-o como
`data/raw/B2W-Reviews01.csv`.

Referência: Real, L., Oshiro, M., Mafra, A. *A Corpus for Sentiment Analysis in
Portuguese: B2W-Reviews01*. Consulte a licença no repositório original.

## Instalação

```bash
git clone https://github.com/SEU_USUARIO/analisador-sentimentos.git
cd analisador-sentimentos
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Como executar

```bash
python baixar_dados.py        # 1. baixa o dataset
python preparar_amostra.py    # 2. gera data/processed/reviews_clean.csv
# 3. executar o pré-processamento/treinamento (src/preprocessamento.py, src/treinamento.py)
# 4. executar a avaliação (src/avaliacao.py)
streamlit run app.py          # 5. interface
```

## Estrutura

- `src/`: pré-processamento, modelos e avaliação
- `models/`: modelos treinados (.pkl)
- `reports/`: métricas e figuras
