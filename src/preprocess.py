# src/preprocess.py
from pathlib import Path
import pandas as pd
import numpy as np

# Project root (one level above src)
BASE_DIR = Path(__file__).resolve().parents[1]
DEFAULT_DATA_PATH = BASE_DIR / "data" / "diabetes.csv"

def load_data(path=None):
    """Load CSV. If path is None, load data/diabetes.csv in project root."""
    path = Path(path) if path else DEFAULT_DATA_PATH
    df = pd.read_csv(path)
    return df

def preprocess(df):
    """Simple preprocessing for Pima dataset: replace 0s with median for certain cols."""
    cols_with_zero = ['Glucose','BloodPressure','SkinThickness','Insulin','BMI']
    for col in cols_with_zero:
        if col in df.columns:
            df[col].replace(0, np.nan, inplace=True)
            df[col].fillna(df[col].median(), inplace=True)

    df = df.drop_duplicates().reset_index(drop=True)
    return df

if __name__ == "__main__":
    df = load_data()
    df = preprocess(df)
    print("Preprocessing done. Shape:", df.shape)
    print(df.head())
