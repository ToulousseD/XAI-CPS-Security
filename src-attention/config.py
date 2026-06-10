import torch
import os

# =========================
# BASE DIRECTORY
# =========================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# =========================
# DATASET PATHS
# =========================
DATASET_DIR = os.path.join(BASE_DIR, "Dataset")

NORMAL_DATA_PATH = os.path.join(DATASET_DIR, "normal.csv")
ATTACK_DATA_PATH = os.path.join(DATASET_DIR, "attack.csv")
MERGED_DATA_PATH = os.path.join(DATASET_DIR, "merged.csv")

# =========================
# MODEL PATHS
# =========================
MODEL_DIR = os.path.join(BASE_DIR, "models")

MODEL_PATH = os.path.join(MODEL_DIR, "lstm_autoencoder.pth")
SCALER_PATH = os.path.join(MODEL_DIR, "scaler.pkl")

# =========================
# TRAINING CONFIG
# =========================
SEQUENCE_LENGTH = 50
BATCH_SIZE = 64
EPOCHS = 20
LEARNING_RATE = 1e-3

# =========================
# DEVICE
# =========================
DEVICE = "cuda:1" if torch.cuda.is_available() else "cpu"