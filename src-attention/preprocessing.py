import pandas as pd
import numpy as np
from sklearn.preprocessing import MinMaxScaler
import joblib
from config import SCALER_PATH
import random


def load_data(path):
    df = pd.read_csv(path)
    df.columns = df.columns.str.strip()

    drop_cols = []
    for col in df.columns:
        if col.lower() in ["timestamp", "normal/attack"]:
            drop_cols.append(col)

    df = df.drop(columns=drop_cols)
    df = df.apply(pd.to_numeric, errors="coerce")
    df = df.dropna()

    return df


def fit_scaler(df):
    scaler = MinMaxScaler()
    scaled = scaler.fit_transform(df)

    joblib.dump(scaler, SCALER_PATH)
    return scaled, scaler


def transform_scaler(df):
    scaler = joblib.load(SCALER_PATH)
    return scaler.transform(df)


def create_sequences_generator(data, seq_len, batch_size=512):
    n = len(data)

    for i in range(0, n - seq_len, batch_size):
        batch = []

        for j in range(i, min(i + batch_size, n - seq_len)):
            batch.append(data[j:j + seq_len])

        yield np.array(batch, dtype=np.float32)

def get_random_sequence(data, seq_len):
    n = len(data)
    start = random.randint(0, n - seq_len)
    sequence = data[start:start + seq_len]

    return np.array([sequence], dtype=np.float32)