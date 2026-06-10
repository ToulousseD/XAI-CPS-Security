import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import os

from config import *
from preprocessing import load_data, fit_scaler, create_sequences
from dataset import TimeSeriesDataset
from model import LSTMAutoencoderAttention


def train():
    # =========================
    # ENSURE MODEL DIRECTORY EXISTS ✅
    # =========================
    os.makedirs(MODEL_DIR, exist_ok=True)

    print("Loading NORMAL data...")

    # =========================
    # LOAD DATA ✅ FIXED
    # =========================
    df = load_data(NORMAL_DATA_PATH)

    print("Scaling...")
    scaled_data, scaler = fit_scaler(df)

    print("Creating sequences...")
    sequences = create_sequences(scaled_data, SEQUENCE_LENGTH)

    dataset = TimeSeriesDataset(sequences)
    loader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True)

    n_features = sequences.shape[2]

    model = LSTMAutoencoderAttention(n_features).to(DEVICE)

    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)

    model.train()

    print("Training...")
    for epoch in range(EPOCHS):
        total_loss = 0

        for batch in loader:
            batch = batch.to(DEVICE)

            output, _ = model(batch)
            loss = criterion(output, batch)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            total_loss += loss.item()

        print(f"Epoch {epoch+1}/{EPOCHS}, Loss: {total_loss/len(loader):.6f}")

    # =========================
    # SAVE MODEL ✅ USE CONFIG PATH
    # =========================
    torch.save(model.state_dict(), MODEL_PATH)
    print("Model saved!")


if __name__ == "__main__":
    train()