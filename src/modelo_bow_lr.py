
import pandas as pd
import joblib

from sklearn.feature_extraction.text import CountVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score
)

# 1. Carregar os dados
treino = pd.read_csv(
    "data/processed/treino.csv",
    encoding="utf-8-sig"
)

teste = pd.read_csv(
    "data/processed/teste.csv",
    encoding="utf-8-sig"
)

X_train = treino["texto_processado"]
y_train = treino["sentimento"]

X_test = teste["texto_processado"]
y_test = teste["sentimento"]

# 2. Criar representação Bag of Words
vetorizador = CountVectorizer(
    max_features=20000,
    ngram_range=(1, 1)
)

X_train_bow = vetorizador.fit_transform(X_train)
X_test_bow = vetorizador.transform(X_test)

# 3. Criar e treinar Regressão Logística
modelo = LogisticRegression(
    max_iter=1000,
    random_state=42
)

modelo.fit(X_train_bow, y_train)

# 4. Fazer previsões
previsoes = modelo.predict(X_test_bow)

# 5. Avaliar
print("===== BAG OF WORDS + REGRESSÃO LOGÍSTICA =====")

print("\nAcurácia:")
print(round(accuracy_score(y_test, previsoes), 4))

print("\nF1-score macro:")
print(round(f1_score(
    y_test,
    previsoes,
    average="macro"
), 4))

print("\nRelatório de classificação:")
print(classification_report(
    y_test,
    previsoes,
    zero_division=0
))

print("\nMatriz de confusão:")
print(confusion_matrix(
    y_test,
    previsoes,
    labels=["negativo", "neutro", "positivo"]
))

# 6. Salvar
joblib.dump(
    modelo,
    "models/modelo_bow_lr.pkl"
)

joblib.dump(
    vetorizador,
    "models/vetorizador_bow_lr.pkl"
)

print("\nModelo e vetorizador salvos com sucesso!")
