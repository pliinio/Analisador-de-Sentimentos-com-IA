from pathlib import Path
import urllib.request

URL = "https://raw.githubusercontent.com/americanas-tech/b2w-reviews01/master/B2W-Reviews01.csv"
DESTINO = Path("data/raw/B2W-Reviews01.csv")

DESTINO.parent.mkdir(parents=True, exist_ok=True)

if DESTINO.exists():
    print("Arquivo já existe:", DESTINO)
else:
    print("Baixando B2W-Reviews01 (pode demorar)...")
    urllib.request.urlretrieve(URL, DESTINO)
    print("Concluído:", DESTINO)