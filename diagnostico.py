
import pandas as pd

df = pd.read_csv(
    "data/raw/B2W-Reviews01.csv",
    sep=",",
    encoding="utf-8",
    low_memory=False
)

# Verificar textos ausentes e vazios
textos_ausentes = df["review_text"].isna().sum()

textos_vazios = (
    df["review_text"]
    .fillna("")
    .str.strip()
    .eq("")
    .sum()
)

# Verificar duplicatas
duplicatas_completas = df.duplicated().sum()

duplicatas_texto_nota = df.duplicated(
    subset=["review_text", "overall_rating"]
).sum()

# Remover temporariamente textos ausentes ou vazios
df_validos = df[
    df["review_text"].notna()
    & df["review_text"].str.strip().ne("")
].copy()

# Criar sentimentos
def classificar_sentimento(nota):
    if nota <= 2:
        return "negativo"
    elif nota == 3:
        return "neutro"
    return "positivo"

df_validos["sentimento"] = (
    df_validos["overall_rating"]
    .apply(classificar_sentimento)
)

print("===== DIAGNÓSTICO =====")
print("Total original:", len(df))
print("Textos ausentes:", textos_ausentes)
print("Textos vazios:", textos_vazios)
print("Duplicatas completas:", duplicatas_completas)
print("Duplicatas de texto + nota:", duplicatas_texto_nota)

print("\n===== BASE COM TEXTOS VÁLIDOS =====")
print("Total:", len(df_validos))

print("\n===== DISTRIBUIÇÃO DAS CLASSES VÁLIDAS =====")
print(df_validos["sentimento"].value_counts())

print("\n===== PERCENTUAL DAS CLASSES VÁLIDAS =====")
print(
    df_validos["sentimento"]
    .value_counts(normalize=True)
    .mul(100)
    .round(2)
)

print("\n===== EXEMPLOS DE TEXTOS =====")
for texto in df_validos["review_text"].head(10):
    print("-", texto[:200])
