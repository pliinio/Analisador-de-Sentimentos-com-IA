
import re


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
