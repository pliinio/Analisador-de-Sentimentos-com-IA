
import pandas as pd
from sklearn.model_selection import train_test_split

# 1. Carregar os dados pré-processados
arquivo = "data/processed/reviews_preprocessed.csv"

df = pd.read_csv(arquivo, encoding="utf-8-sig")

print("===== DIVISÃO DOS DADOS =====")
print("Total de registros:", len(df))

# 2. Definir variáveis
X = df["texto_processado"]
y = df["sentimento"]

# 3. Separar treinamento e teste
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    stratify=y,
    random_state=42
)

# 4. Conferir os resultados
print("\n===== TAMANHO DOS CONJUNTOS =====")
print("Treinamento:", len(X_train))
print("Teste:", len(X_test))

print("\n===== DISTRIBUIÇÃO DO TREINAMENTO =====")
print(y_train.value_counts())
print(y_train.value_counts(normalize=True).mul(100).round(2))

print("\n===== DISTRIBUIÇÃO DO TESTE =====")
print(y_test.value_counts())
print(y_test.value_counts(normalize=True).mul(100).round(2))

# 5. Salvar os conjuntos para auditoria e reprodutibilidade
treino = pd.DataFrame({
    "texto_processado": X_train,
    "sentimento": y_train
})

teste = pd.DataFrame({
    "texto_processado": X_test,
    "sentimento": y_test
})

treino.to_csv(
    "data/processed/treino.csv",
    index=False,
    encoding="utf-8-sig"
)

teste.to_csv(
    "data/processed/teste.csv",
    index=False,
    encoding="utf-8-sig"
)

print("\nArquivos de treinamento e teste salvos!")
