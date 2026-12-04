
import pandas as pd
import joblib

from pathlib import Path
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    classification_report,
    confusion_matrix
)

BASE_DIR = Path(__file__).resolve().parent.parent

CAMINHO_TREINO = BASE_DIR / "data" / "processed" / "treino.csv"
CAMINHO_TESTE = BASE_DIR / "data" / "processed" / "teste.csv"

PASTA_MODELOS = BASE_DIR / "models"
PASTA_RELATORIOS = BASE_DIR / "reports"

# Carregar dados
treino = pd.read_csv(CAMINHO_TREINO)
teste = pd.read_csv(CAMINHO_TESTE)

X_treino = treino["texto_processado"].fillna("")
y_treino = treino["sentimento"]

X_teste = teste["texto_processado"].fillna("")
y_teste = teste["sentimento"]

# Vetorização BoW
vetorizador = CountVectorizer(
    max_features=20000,
    ngram_range=(1, 1)
)

X_treino_vec = vetorizador.fit_transform(X_treino)
X_teste_vec = vetorizador.transform(X_teste)

# Regressão Logística com balanceamento
modelo = LogisticRegression(
    max_iter=1000,
    random_state=42,
    class_weight="balanced"
)

modelo.fit(X_treino_vec, y_treino)

# Previsões
previsoes = modelo.predict(X_teste_vec)

# Métricas
print("\n===== BOW + REGRESSÃO LOGÍSTICA BALANCEADA =====")

print(f"Acurácia: {accuracy_score(y_teste, previsoes):.4f}")
print(f"F1 Macro: {f1_score(y_teste, previsoes, average='macro'):.4f}")

print("\nRelatório de classificação:")
print(classification_report(
    y_teste,
    previsoes,
    zero_division=0
))

print("\nMatriz de confusão:")
print(confusion_matrix(
    y_teste,
    previsoes,
    labels=["negativo", "neutro", "positivo"]
))

# Salvar modelo e vetorizador
joblib.dump(
    modelo,
    PASTA_MODELOS / "modelo_bow_lr_balanceado.pkl"
)

joblib.dump(
    vetorizador,
    PASTA_MODELOS / "vetorizador_bow_lr_balanceado.pkl"
)

# Salvar previsões e métricas
resultado = pd.DataFrame({
    "sentimento_real": y_teste,
    "sentimento_previsto": previsoes
})

resultado.to_csv(
    PASTA_RELATORIOS / "previsoes_bow_lr_balanceado.csv",
    index=False,
    encoding="utf-8-sig"
)

print("\nModelo balanceado treinado e salvo com sucesso!")
