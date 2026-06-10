import torch
import numpy as np
import pandas as pd

from sklearn.metrics import classification_report

from config import *
from preprocessing import load_data, transform_scaler, create_sequences_generator
from model import LSTMAutoencoderAttention

# XAI + Threat Mapping
from xai import get_top_k_sensors, map_to_threat


# =========================================================
# RECONSTRUCTION ERROR (GENERATOR BASED)
# =========================================================
def compute_reconstruction_error_generator(model, generator):
    model.eval()

    all_errors = []
    all_sensor_errors = []

    with torch.no_grad():
        for batch in generator:
            batch = torch.tensor(batch, dtype=torch.float32).to(DEVICE)

            outputs, attn = model(batch)

            # Global error
            loss = torch.mean((outputs - batch) ** 2, dim=(1, 2))
            all_errors.extend(loss.cpu().numpy())

            # Per-feature error
            sensor_err = ((outputs - batch) ** 2).mean(dim=1)
            all_sensor_errors.extend(sensor_err.cpu().numpy())

    return np.array(all_errors), np.array(all_sensor_errors)


# =========================================================
# MAIN DETECTION PIPELINE
# =========================================================
def detect():
    print("=" * 60)
    print("  STEP 1 — BASELINE DETECTION")
    print("=" * 60)

    print("Loading model...")

    # =========================
    # LOAD NORMAL DATA (FOR THRESHOLD)
    # =========================
    normal_df = load_data(NORMAL_DATA_PATH)
    normal_scaled = transform_scaler(normal_df)

    n_features = normal_scaled.shape[1]

    model = LSTMAutoencoderAttention(n_features).to(DEVICE)
    model.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE))
    model.eval()

    print("\nComputing threshold using NORMAL data...")

    normal_gen = create_sequences_generator(normal_scaled, SEQUENCE_LENGTH)

    normal_errors, _ = compute_reconstruction_error_generator(model, normal_gen)

    # ✅ FIXED THRESHOLD
    threshold = np.percentile(normal_errors, 95)

    print(f"Threshold set to: {threshold:.6f}  (at 95th percentile)")

    # =========================
    # LOAD MERGED DATA
    # =========================
    print("\nRunning detection on MERGED data...")

    merged_df_full = pd.read_csv(MERGED_DATA_PATH)
    merged_df_full.columns = merged_df_full.columns.str.strip()

    labels_raw = merged_df_full["Normal/Attack"]

    features = merged_df_full.drop(columns=["Normal/Attack", "Timestamp"], errors="ignore")

    for col in features.columns:
        features[col] = pd.to_numeric(features[col], errors="coerce")

    combined = features.copy()
    combined["label"] = labels_raw
    combined = combined.dropna()

    features_clean = combined.drop(columns=["label"])
    labels_clean = combined["label"].values

    feature_names = features_clean.columns.tolist()

    merged_scaled = transform_scaler(features_clean)

    merged_gen = create_sequences_generator(merged_scaled, SEQUENCE_LENGTH)

    # =========================
    # DETECTION LOOP
    # =========================
    errors = []
    predictions = []
    sensor_errors_all = []

    model.eval()

    with torch.no_grad():
        for batch in merged_gen:
            batch = torch.tensor(batch, dtype=torch.float32).to(DEVICE)

            outputs, _ = model(batch)

            # Global error
            loss = torch.mean((outputs - batch) ** 2, dim=(1, 2))
            batch_errors = loss.cpu().numpy()

            # Per-feature error
            sensor_err = ((outputs - batch) ** 2).mean(dim=1).cpu().numpy()

            batch_preds = (batch_errors > threshold).astype(int)

            errors.extend(batch_errors)
            predictions.extend(batch_preds)
            sensor_errors_all.extend(sensor_err)

    errors = np.array(errors)
    predictions = np.array(predictions)
    sensor_errors_all = np.array(sensor_errors_all)

    # =========================
    # LABEL ALIGNMENT
    # =========================
    labels = (labels_clean == "Attack").astype(int)
    labels = labels[SEQUENCE_LENGTH:SEQUENCE_LENGTH + len(errors)]

    # =========================
    # RESULTS
    # =========================
    print("\n===== ERROR STATS =====")
    print("Min error:", errors.min())
    print("Max error:", errors.max())
    print("Mean error:", errors.mean())

    print("\n===== DETECTION RESULTS =====")
    print("Total anomalies detected:", np.sum(predictions))

    print("\n===== CLASSIFICATION REPORT =====")
    print(classification_report(labels, predictions))

    # =========================================================
    # XAI + THREAT REASONING (FOR FIRST FEW ANOMALIES)
    # =========================================================
    print("\n" + "=" * 60)
    print("  STEP 2 — XAI + THREAT ANALYSIS")
    print("=" * 60)

    anomaly_indices = np.where(predictions == 1)[0]

    if len(anomaly_indices) == 0:
        print("No anomalies detected.")
        return errors, predictions

    print(f"\nAnalyzing first {min(3, len(anomaly_indices))} anomalies...\n")

    for idx in anomaly_indices[:3]:

        sensor_error = sensor_errors_all[idx]

        top_sensors = get_top_k_sensors(sensor_error, feature_names)
        threat = map_to_threat(top_sensors)

        print(f"Anomaly #{idx}")
        print(f"Top Sensors: {top_sensors}")
        print(f"Threat Type: {threat}")
        print("-" * 40)

    return errors, predictions


# =========================================================
# RUN
# =========================================================
if __name__ == "__main__":
    detect()