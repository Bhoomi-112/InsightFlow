import os
import requests
import pandas as pd
from pathlib import Path

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
ZOMATO_URL = "https://raw.githubusercontent.com/AIbot7/Dataset/master/zomato.csv"
ZOMATO_FILENAME = "zomato.csv"
ENCODING = "latin-1"


def download_zomato_data(force: bool = False) -> Path:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    dest = DATA_DIR / ZOMATO_FILENAME

    if dest.exists() and not force:
        return dest

    print(f"Downloading Zomato dataset from {ZOMATO_URL} ...")
    resp = requests.get(ZOMATO_URL, timeout=60)
    resp.raise_for_status()
    dest.write_bytes(resp.content)
    print(f"Saved to {dest} ({len(resp.content):,} bytes)")
    return dest


def load_zomato_data(country_code: int = 1, force_download: bool = False) -> pd.DataFrame:
    path = download_zomato_data(force=force_download)
    df = pd.read_csv(path, encoding=ENCODING)
    if country_code is not None:
        df = df[df["Country Code"] == country_code].copy()
    return df
