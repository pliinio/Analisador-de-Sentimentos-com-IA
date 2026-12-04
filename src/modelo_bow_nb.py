
import pandas as pd
import joblib

from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score
)

# 1. Carregar os conjuntos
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

# Importante: apenas transformamos o teste.
# Não aprendemos vocabulário com os dados de teste.
X_test_bow = vetorizador.transform(X_test)

# 3. Treinar Naive Bayes
modelo = MultinomialNB()

modelo.fit(X_train_bow, y_train)

# 4. Fazer previsões
previsoes = modelo.predict(X_test_bow)

# 5. Avaliar resultados
print("===== BAG OF WORDS + NAIVE BAYES =====")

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

# 6. Salvar modelo e vetorizador
joblib.dump(
    modelo,
    "models/modelo_bow_nb.pkl"
)

joblib.dump(
    vetorizador,
    "models/vetorizador_bow.pkl"
)

print("\nModelo e vetorizador salvos com sucesso!")
