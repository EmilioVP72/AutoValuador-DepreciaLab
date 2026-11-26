from pathlib import Path
import pandas as pd
import kagglehub
from kagglehub import KaggleDatasetAdapter

DATASET_HANDLE = "nehalbirla/vehicle-dataset-from-cardekho"
DATA_DIR = Path(__file__).resolve().parent / "data"

FILES_MAP = {
    "depreciation": ("car data.csv", DATA_DIR / "car_data.csv"),
    "market_v3": ("Car details v3.csv", DATA_DIR / "car_details_v3.csv"),
}


def load_raw_datasets(force_download: bool = False) -> dict[str, pd.DataFrame]:
    """
    Carga los datasets desde caché local en ./data o los descarga desde KaggleHub
    usando KaggleDatasetAdapter.PANDAS para máxima velocidad y soporte offline.
    """
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    datasets: dict[str, pd.DataFrame] = {}

    for key, (kaggle_filename, local_csv_path) in FILES_MAP.items():
        if local_csv_path.exists() and not force_download:
            df = pd.read_csv(local_csv_path)
        else:
            df = kagglehub.dataset_load(
                KaggleDatasetAdapter.PANDAS,
                DATASET_HANDLE,
                kaggle_filename,
            )
            df.to_csv(local_csv_path, index=False)
        datasets[key] = df

    return datasets


if __name__ == "__main__":
    loaded = load_raw_datasets()
    for name, frame in loaded.items():
        print(f"\n=== {name.upper()} ({frame.shape[0]} filas x {frame.shape[1]} columnas) ===")
        print("Columnas:", list(frame.columns))
        print(frame.head(3))
        print("\nNulos por columna:\n", frame.isna().sum())
