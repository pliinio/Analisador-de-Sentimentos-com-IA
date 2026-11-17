
import pandas as pd
from sklearn.model_selection import train_test_split

# ==========================================
# 1. CARREGAR A BASE ORIGINAL
# ==========================================

arquivo = "data/raw/B2W-Reviews01.csv"

df = pd.read_csv(
    arquivo,
    sep=",",
    encoding="utf-8",
    low_memory=False
)

print("Registros originais:", len(df))

# ==========================================
# 2. REMOVER TEXTOS AUSENTES OU VAZIOS
# ==========================================

df = df[
    df["review_text"].notna()
    & df["review_text"].str.strip().ne("")
].copy()

print("Após remover textos vazios:", len(df))

# ==========================================
# 3. IDENTIFICAR TEXTOS COM NOTAS CONFLITANTES
# ==========================================

notas_por_texto = df.groupby("review_text")[
    "overall_rating"
].nunique()

textos_conflitantes = notas_por_texto[
    notas_por_texto > 1
].index

print(
    "Textos com notas conflitantes:",
    len(textos_conflitantes)
)

df = df[
    ~df["review_text"].isin(textos_conflitantes)
].copy()

print("Após remover conflitos:", len(df))

# ==========================================
# 4. REMOVER TEXTOS REPETIDOS
# ==========================================

antes = len(df)

df = df.drop_duplicates(
    subset=["review_text"],
    keep="first"
).copy()

print("Repetições removidas:", antes - len(df))
print("Registros únicos:", len(df))

# ==========================================
# 5. CONVERTER NOTAS EM SENTIMENTOS
# ==========================================

def classificar_sentimento(nota):
    if nota <= 2:
        return "negativo"
    elif nota == 3:
        return "neutro"
    else:
        return "positivo"

df["sentimento"] = (
    df["overall_rating"].apply(classificar_sentimento)
)

# ==========================================
# 6. SELECIONAR AMOSTRA ESTRATIFICADA
# ==========================================

tamanho_amostra = 20000

if len(df) < tamanho_amostra:
    raise ValueError("A base possui menos de 20 mil registros válidos.")

amostra, _ = train_test_split(
    df,
    train_size=tamanho_amostra,
    stratify=df["sentimento"],
    random_state=42
)

# Manter somente os campos necessários
amostra = amostra[
    ["review_text", "overall_rating", "sentimento"]
].copy()

# ==========================================
# 7. SALVAR RESULTADO
# ==========================================

destino = "data/processed/reviews_clean.csv"

amostra.to_csv(
    destino,
    index=False,
    encoding="utf-8-sig"
)

# ==========================================
# 8. APRESENTAR RESULTADOS
# ==========================================

print("\n===== RESULTADO FINAL =====")
print("Total selecionado:", len(amostra))

print("\nDistribuição das classes:")
print(amostra["sentimento"].value_counts())

print("\nPercentual das classes:")
print(
    amostra["sentimento"]
    .value_counts(normalize=True)
    .mul(100)
    .round(2)
)

print("\nArquivo salvo em:", destino)
print("\nPreparação concluída!")
