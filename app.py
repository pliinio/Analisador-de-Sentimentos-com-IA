
import streamlit as st
import joblib
import pandas as pd

from pathlib import Path
from src.limpeza import limpar_texto


# ==========================================================
# CONFIGURAÇÕES
# ==========================================================

BASE_DIR = Path(__file__).resolve().parent
PASTA_MODELOS = BASE_DIR / "models"

st.set_page_config(
    page_title="Analisador de Sentimentos",
    page_icon="💬",
    layout="centered"
)


# ==========================================================
# MODELOS DISPONÍVEIS
# ==========================================================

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
    },
    "BoW + Regressão Logística Balanceada": {
        "modelo": "modelo_bow_lr_balanceado.pkl",
        "vetorizador": "vetorizador_bow_lr_balanceado.pkl"
    }
}


# ==========================================================
# CARREGAMENTO DOS MODELOS
# ==========================================================

@st.cache_resource
def carregar_modelos():

    modelos_carregados = {}

    for nome, arquivos in EXPERIMENTOS.items():

        caminho_modelo = PASTA_MODELOS / arquivos["modelo"]
        caminho_vetorizador = PASTA_MODELOS / arquivos["vetorizador"]

        if not caminho_modelo.exists():
            raise FileNotFoundError(
                f"Modelo não encontrado: {caminho_modelo}"
            )

        if not caminho_vetorizador.exists():
            raise FileNotFoundError(
                f"Vetorizador não encontrado: {caminho_vetorizador}"
            )

        modelos_carregados[nome] = {
            "modelo": joblib.load(caminho_modelo),
            "vetorizador": joblib.load(caminho_vetorizador)
        }

    return modelos_carregados


# ==========================================================
# INTERFACE
# ==========================================================

st.title("💬 Analisador de Sentimentos")

st.write(
    """
    Sistema de classificação automática de sentimentos em
    avaliações de produtos.

    Digite uma avaliação e descubra se o sentimento expresso
    é positivo, negativo ou neutro.
    """
)

st.divider()

# Seleção do modelo
nome_modelo = st.selectbox(
    "Selecione o modelo de classificação:",
    list(EXPERIMENTOS.keys()),
    index=2
)

# Campo de texto
texto_usuario = st.text_area(
    "Digite sua avaliação:",
    placeholder="Exemplo: O produto chegou rápido e possui ótima qualidade!",
    height=150
)

# Botão de análise
if st.button("Analisar sentimento", type="primary", use_container_width=True):

    if not texto_usuario.strip():

        st.warning("Digite uma avaliação antes de continuar.")

    else:

        try:

            # Carregar modelos
            modelos = carregar_modelos()

            modelo_selecionado = modelos[nome_modelo]["modelo"]
            vetorizador = modelos[nome_modelo]["vetorizador"]

            # Aplicar o mesmo pré-processamento do treinamento
            texto_processado = limpar_texto(texto_usuario)

            if not texto_processado:

                st.warning("Não foi possível identificar texto válido na avaliação.")

            else:

                # Transformar texto em representação numérica
                texto_vetorizado = vetorizador.transform(
                    [texto_processado]
                )

                # Realizar classificação
                previsao = modelo_selecionado.predict(
                    texto_vetorizado
                )[0]

                # Obter probabilidades estimadas
                probabilidades = modelo_selecionado.predict_proba(
                    texto_vetorizado
                )[0]

                classes = modelo_selecionado.classes_

                resultados = pd.DataFrame({
                    "Sentimento": classes,
                    "Probabilidade": probabilidades
                })

                resultados = resultados.sort_values(
                    "Probabilidade",
                    ascending=False
                )

                # Resultado principal
                st.divider()
                st.subheader("Resultado da análise")

                cores = {
                    "positivo": "🟢",
                    "negativo": "🔴",
                    "neutro": "🟡"
                }

                st.success(
                    f"{cores.get(previsao, '🔎')} Sentimento identificado: "
                    f"**{previsao.upper()}**"
                )

                st.caption(f"Modelo utilizado: {nome_modelo}")

                # Probabilidades
                st.subheader("Probabilidades estimadas por classe")

                for _, linha in resultados.iterrows():

                    classe = linha["Sentimento"]
                    probabilidade = float(linha["Probabilidade"])

                    st.write(
                        f"**{classe.capitalize()} — "
                        f"{probabilidade:.2%}**"
                    )

                    st.progress(probabilidade)

                # Texto processado
                with st.expander("Ver texto após pré-processamento"):

                    st.write(texto_processado)

                st.caption(
                    "As probabilidades são estimativas produzidas pelo "
                    "classificador e não necessariamente representam "
                    "confiança calibrada."
                )

        except Exception as erro:

            st.error(f"Erro ao realizar classificação: {erro}")


# ==========================================================
# RODAPÉ
# ==========================================================

st.divider()

st.caption(
    "Projeto acadêmico de Inteligência Artificial | "
    "Classificação Automática de Sentimentos em Avaliações de Produtos"
)
