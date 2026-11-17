
import pandas as pd

arquivo = "data/raw/B2W-Reviews01.csv"

# O README do corpus indica o ponto e vírgula como separador.
df = pd.read_csv(
    arquivo,
    sep=None,
    engine="python",
    encoding="utf-8"
)

# Caso o arquivo tenha sido interpretado como uma única coluna,
# tenta novamente usando vírgula como separador.
if len(df.columns) == 1:
    df = pd.read_csv(
        arquivo,
        sep=",",
        encoding="utf-8",
        low_memory=False
    )

print("\n===== DIMENSÕES DA BASE =====")
print("Linhas e colunas:", df.shape)

print("\n===== NOMES DAS COLUNAS =====")
print(df.columns.tolist())

print("\n===== PRIMEIRAS 5 AVALIAÇÕES =====")
print(df[["review_text", "overall_rating"]].head())

print("\n===== VALORES AUSENTES =====")
print(df[["review_text", "overall_rating"]].isna().sum())

print("\n===== DISTRIBUIÇÃO DAS NOTAS =====")
print(df["overall_rating"].value_counts().sort_index())

print("\n===== DISTRIBUIÇÃO DOS SENTIMENTOS =====")

def classificar_sentimento(nota):
    if nota <= 2:
        return "negativo"
    elif nota == 3:
        return "neutro"
    else:
        return "positivo"

df["sentimento"] = df["overall_rating"].apply(classificar_sentimento)

print(df["sentimento"].value_counts())
print("\nPercentual por sentimento:")
print(df["sentimento"].value_counts(normalize=True).mul(100).round(2))
