
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import joblib

from pathlib import Path
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    classification_report,
    confusion_matrix
)

# ==========================================================
# CONFIGURAÇÕES
# ==========================================================

BASE_DIR = Path(__file__).resolve().parent.parent

CAMINHO_TESTE = BASE_DIR / "data" / "processed" / "teste.csv"
PASTA_MODELOS = BASE_DIR / "models"
PASTA_FIGURAS = BASE_DIR / "reports" / "figures"
PASTA_RELATORIOS = BASE_DIR / "reports"

PASTA_FIGURAS.mkdir(parents=True, exist_ok=True)

CLASSES = ["negativo", "neutro", "positivo"]

# Cada experimento utiliza seu próprio modelo e vetorizador
EXPERIMENTOS = {
    "BoW + Naive Bayes": {
        "modelo": "modelo_bow_nb.pkl",
        "vetorizador": "vetorizador_bow.pkl"
    },
    "TF-IDF + Naive Bayes": {
        "modelo": "modelo_tfidf_nb.pkl",
        "vetorizador": "vetorizador_tfidf.pkl"
    },
    "BoW + Regressão Logística": {
        "modelo": "modelo_bow_lr.pkl",
        "vetorizador": "vetorizador_bow_lr.pkl"
    },
    "TF-IDF + Regressão Logística": {
        "modelo": "modelo_tfidf_lr.pkl",
        "vetorizador": "vetorizador_tfidf_lr.pkl"
    }
}


# ==========================================================
# CARREGAMENTO DOS DADOS
# ==========================================================

print("\n===== AVALIAÇÃO DOS MODELOS =====")

teste = pd.read_csv(CAMINHO_TESTE)

X_teste = teste["texto_processado"].fillna("")
y_teste = teste["sentimento"]

resultados = []
previsoes_modelos = {}


# ==========================================================
# AVALIAÇÃO INDIVIDUAL DOS MODELOS
# ==========================================================

for nome, arquivos in EXPERIMENTOS.items():

    print(f"\nAvaliando: {nome}")

    caminho_modelo = PASTA_MODELOS / arquivos["modelo"]
    caminho_vetorizador = PASTA_MODELOS / arquivos["vetorizador"]

    modelo = joblib.load(caminho_modelo)
    vetorizador = joblib.load(caminho_vetorizador)

    X_transformado = vetorizador.transform(X_teste)
    previsoes = modelo.predict(X_transformado)

    previsoes_modelos[nome] = previsoes

    acuracia = accuracy_score(y_teste, previsoes)
    f1_macro = f1_score(y_teste, previsoes, average="macro")

    resultados.append({
        "Experimento": nome,
        "Acurácia": acuracia,
        "F1 Macro": f1_macro
    })

    print(f"Acurácia: {acuracia:.4f}")
    print(f"F1 Macro: {f1_macro:.4f}")

    # Relatório detalhado por classe
    relatorio = classification_report(
        y_teste,
        previsoes,
        labels=CLASSES,
        output_dict=True,
        zero_division=0
    )

    pd.DataFrame(relatorio).transpose().to_csv(
        PASTA_RELATORIOS / f"relatorio_{arquivos['modelo'].replace('.pkl', '')}.csv",
        encoding="utf-8-sig"
    )

    # Matriz de confusão
    matriz = confusion_matrix(
        y_teste,
        previsoes,
        labels=CLASSES
    )

    plt.figure(figsize=(7, 5))

    sns.heatmap(
        matriz,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=CLASSES,
        yticklabels=CLASSES
    )

    plt.title(f"Matriz de Confusão — {nome}")
    plt.xlabel("Sentimento previsto")
    plt.ylabel("Sentimento real")
    plt.tight_layout()

    nome_arquivo = nome.lower().replace(" ", "_").replace("+", "mais")

    plt.savefig(
        PASTA_FIGURAS / f"matriz_{nome_arquivo}.png",
        dpi=300
    )

    plt.close()


# ==========================================================
# COMPARAÇÃO GERAL
# ==========================================================

df_resultados = pd.DataFrame(resultados)

df_resultados.to_csv(
    PASTA_RELATORIOS / "comparacao_modelos.csv",
    index=False,
    encoding="utf-8-sig"
)

print("\n===== COMPARAÇÃO FINAL =====")
print(df_resultados.to_string(index=False))


# Gráfico comparativo de métricas
df_grafico = df_resultados.set_index("Experimento")

df_grafico.plot(
    kind="bar",
    figsize=(10, 6),
    ylim=(0, 1),
    rot=15
)

plt.title("Comparação de desempenho dos modelos")
plt.ylabel("Pontuação")
plt.xlabel("Experimento")
plt.legend(loc="lower right")
plt.grid(axis="y", linestyle="--", alpha=0.4)
plt.tight_layout()

plt.savefig(
    PASTA_FIGURAS / "comparacao_modelos.png",
    dpi=300
)

plt.close()

# ==========================================================
# ANÁLISE DOS ERROS DA CLASSE NEUTRA
# ==========================================================

MODELO_ANALISE = "BoW + Regressão Logística"

# Recuperar previsões do modelo escolhido
previsoes = previsoes_modelos[MODELO_ANALISE]

# Criar cópia dos dados de teste com as previsões
analise = teste.copy()
analise["sentimento_previsto"] = previsoes

# Filtrar avaliações neutras classificadas incorretamente
erros_neutros = analise[
    (analise["sentimento"] == "neutro") &
    (analise["sentimento_previsto"] != "neutro")
].copy()

# Salvar erros em CSV
erros_neutros.to_csv(
    PASTA_RELATORIOS / "erros_neutros_bow_lr.csv",
    index=False,
    encoding="utf-8-sig"
)

# Estatísticas
total_neutros = (y_teste == "neutro").sum()
total_erros = len(erros_neutros)

print("\n===== ANÁLISE DA CLASSE NEUTRA =====")
print(f"Total de avaliações neutras: {total_neutros}")
print(f"Neutras classificadas incorretamente: {total_erros}")
print(f"Taxa de erro: {total_erros / total_neutros:.2%}")

# Mostrar exemplos para análise qualitativa
print("\n===== EXEMPLOS DE ERROS NEUTROS =====")

colunas_exibicao = [
    "texto_processado",
    "sentimento",
    "sentimento_previsto"
]

print(
    erros_neutros[colunas_exibicao]
    .head(10)
    .to_string(index=False)
)

print("\nArquivos gerados em:")
print(PASTA_RELATORIOS)

# ==========================================================
# CONSOLIDAÇÃO DOS CINCO EXPERIMENTOS
# ==========================================================

print("\n===== CONSOLIDAÇÃO DOS CINCO EXPERIMENTOS =====")

# Carregar previsões do modelo balanceado
caminho_balanceado = (
    PASTA_RELATORIOS / "previsoes_bow_lr_balanceado.csv"
)

df_balanceado = pd.read_csv(caminho_balanceado)

# Verificar se as previsões correspondem ao mesmo conjunto de teste
if len(df_balanceado) != len(teste):
    raise ValueError("Quantidade de previsões diferente do conjunto de teste.")

if not df_balanceado["sentimento_real"].reset_index(drop=True).equals(
    y_teste.reset_index(drop=True)
):
    raise ValueError("Os rótulos reais não correspondem ao conjunto de teste.")

previsoes_balanceado = df_balanceado["sentimento_previsto"].to_numpy()

# Adicionar métricas do modelo balanceado à comparação geral
acuracia_balanceada = accuracy_score(y_teste, previsoes_balanceado)
f1_macro_balanceado = f1_score(
    y_teste,
    previsoes_balanceado,
    average="macro"
)

df_resultados = pd.concat([
    df_resultados,
    pd.DataFrame([{
        "Experimento": "BoW + Regressão Logística Balanceada",
        "Acurácia": acuracia_balanceada,
        "F1 Macro": f1_macro_balanceado
    }])
], ignore_index=True)

# Atualizar tabela geral
df_resultados.to_csv(
    PASTA_RELATORIOS / "comparacao_modelos.csv",
    index=False,
    encoding="utf-8-sig"
)

print("\n===== COMPARAÇÃO GERAL =====")
print(df_resultados.to_string(index=False))

# Organizar previsões dos cinco modelos
todos_modelos = dict(previsoes_modelos)

todos_modelos[
    "BoW + Regressão Logística Balanceada"
] = previsoes_balanceado

# Extrair F1 de cada classe
resultados_f1 = []

for nome, previsoes in todos_modelos.items():

    relatorio = classification_report(
        y_teste,
        previsoes,
        labels=CLASSES,
        output_dict=True,
        zero_division=0
    )

    for classe in CLASSES:
        resultados_f1.append({
            "Experimento": nome,
            "Classe": classe,
            "F1-score": relatorio[classe]["f1-score"]
        })

df_f1 = pd.DataFrame(resultados_f1)

# Salvar tabela por classe
df_f1.to_csv(
    PASTA_RELATORIOS / "f1_por_classe.csv",
    index=False,
    encoding="utf-8-sig"
)

# Gerar gráfico comparativo
plt.figure(figsize=(12, 6))

sns.barplot(
    data=df_f1,
    x="Classe",
    y="F1-score",
    hue="Experimento"
)

plt.title("Comparação do F1-score por classe e experimento")
plt.xlabel("Classe de sentimento")
plt.ylabel("F1-score")
plt.ylim(0, 1)
plt.legend(
    title="Experimento",
    bbox_to_anchor=(1.02, 1),
    loc="upper left"
)

plt.grid(axis="y", linestyle="--", alpha=0.4)
plt.tight_layout()

plt.savefig(
    PASTA_FIGURAS / "comparacao_f1_por_classe.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()

print("\nF1-score por classe:")
print(df_f1.pivot(
    index="Experimento",
    columns="Classe",
    values="F1-score"
).round(4))

print("\nConsolidação concluída!")
print("Arquivos salvos em:", PASTA_RELATORIOS)
