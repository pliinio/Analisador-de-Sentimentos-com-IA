
import pandas as pd
import re

# 1. Carregar a amostra preparada no Dia 1
arquivo = "data/processed/reviews_clean.csv"

df = pd.read_csv(arquivo, encoding="utf-8-sig")

print("===== INÍCIO DO PRÉ-PROCESSAMENTO =====")
print("Registros iniciais:", len(df))


# 2. Função de limpeza textual
def limpar_texto(texto):

    texto = str(texto)

    # Converter para letras minúsculas
    texto = texto.lower()

    # Remover URLs
    texto = re.sub(r"https?://\S+|www\.\S+", " ", texto)

    # Remover pontuação e caracteres especiais,
    # preservando letras acentuadas, números e espaços
    texto = re.sub(
        r"[^a-záàâãéêíóôõúüç0-9\s]",
        " ",
        texto
    )

    # Remover espaços repetidos
    texto = re.sub(r"\s+", " ", texto)

    # Remover espaços no início e no fim
    texto = texto.strip()

    return texto


# 3. Aplicar a limpeza
df["texto_processado"] = df["review_text"].apply(limpar_texto)


# 4. Remover textos que ficaram vazios
antes = len(df)

df = df[df["texto_processado"].str.strip().ne("")].copy()

print("Textos vazios após limpeza:", antes - len(df))


# 5. Identificar textos que ficaram iguais após a limpeza
# e possuem sentimentos diferentes

sentimentos_por_texto = (
    df.groupby("texto_processado")["sentimento"].nunique()
)

textos_conflitantes = sentimentos_por_texto[
    sentimentos_por_texto > 1
].index

print(
    "Textos normalizados com sentimentos conflitantes:",
    len(textos_conflitantes)
)

# Remover grupos conflitantes
df = df[
    ~df["texto_processado"].isin(textos_conflitantes)
].copy()


# 6. Remover duplicatas após a normalização
antes = len(df)

df = df.drop_duplicates(
    subset=["texto_processado"],
    keep="first"
).copy()

print("Duplicatas removidas após limpeza:", antes - len(df))


# 7. Salvar o resultado
colunas = [
    "review_text",
    "texto_processado",
    "overall_rating",
    "sentimento"
]

df = df[colunas]

destino = "data/processed/reviews_preprocessed.csv"

df.to_csv(
    destino,
    index=False,
    encoding="utf-8-sig"
)


# 8. Relatório da execução
print("\n===== RESULTADO FINAL =====")
print("Registros finais:", len(df))

print("\nDistribuição das classes:")
print(df["sentimento"].value_counts())

print("\nExemplos de transformação:")

for _, linha in df.head(5).iterrows():
    print("\nOriginal:", linha["review_text"])
    print("Processado:", linha["texto_processado"])

print("\nArquivo salvo em:", destino)
print("Pré-processamento concluído!")
