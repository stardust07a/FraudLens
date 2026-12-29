"""BAF veri setinin Base.csv dosyasını Kaggle'dan data/ klasörüne indirir.

Kullanım:  python veri_indir.py
Kaggle hesabı gerekmez. İndirilen dosya yaklaşık 86 MB, açılmış hâli 213 MB'tır.
"""
import shutil
import urllib.request
import zipfile
from pathlib import Path

URL = (
    "https://www.kaggle.com/api/v1/datasets/download/"
    "sgpjesus/bank-account-fraud-dataset-neurips-2022/Base.csv"
)
KLASOR = Path(__file__).resolve().parent / "data"
HEDEF = KLASOR / "Base.csv"


def indir():
    if HEDEF.exists():
        print(f"Zaten var: {HEDEF}")
        return
    KLASOR.mkdir(exist_ok=True)
    gecici = KLASOR / "Base.indiriliyor"
    print("İndiriliyor...")
    istek = urllib.request.Request(URL, headers={"User-Agent": "FraudLens"})
    with urllib.request.urlopen(istek) as yanit, open(gecici, "wb") as f:
        shutil.copyfileobj(yanit, f)
    if zipfile.is_zipfile(gecici):
        with zipfile.ZipFile(gecici) as z:
            z.extract("Base.csv", KLASOR)
        gecici.unlink()
    else:
        gecici.rename(HEDEF)
    print(f"Hazır: {HEDEF} ({HEDEF.stat().st_size / 1e6:.0f} MB)")


if __name__ == "__main__":
    indir()
