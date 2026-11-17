
import pandas as pd

df = pd.read_csv(
    "data/raw/B2W-Reviews01.csv",
    sep=",",
    encoding="utf-8",
    low_memory=False
)

# Remover apenas textos ausentes ou vazios
df = df[
    df["review_text"].notna()
    & df["review_text"].str.strip().ne("")
].copy()

# Quantidade de textos repetidos
textos_repetidos = df["review_text"].duplicated().sum()

# Identificar textos associados a mais de uma nota
notas_por_texto = df.groupby("review_text")[
    "overall_rating"
].nunique()

textos_com_notas_diferentes = (
    notas_por_texto > 1
).sum()

print("===== INVESTIGAÇÃO DE DUPLICATAS =====")
print("Textos repetidos:", textos_repetidos)

print(
    "Textos associados a notas diferentes:",
    textos_com_notas_diferentes
)

# Mostrar alguns exemplos de textos com notas diferentes
conflitos = (
    df.groupby("review_text")["overall_rating"]
    .nunique()
)

textos_conflitantes = conflitos[
    conflitos > 1
].index

print("\n===== EXEMPLOS DE CONFLITOS =====")

for texto in list(textos_conflitantes[:10]):
    registros = df[
        df["review_text"] == texto
    ]

    print("\nTexto:", texto[:200])
    print("Notas:", registros["overall_rating"].tolist())
