import torch
import numpy as np


def compute_feature_importance(outputs, inputs):
    """
    Compute per-feature reconstruction error
    outputs, inputs: (B, T, F)
    returns: (B, F)
    """
    squared_error = (outputs - inputs) ** 2
    feature_error = squared_error.mean(dim=1)
    return feature_error


def get_top_k_features(feature_error, feature_names, k=5):
    """
    feature_error: (F,)
    """
    indices = np.argsort(feature_error)[::-1][:k]
    return [(feature_names[i], feature_error[i]) for i in indices]


def extract_attention(attn_weights):
    """
    attn_weights: (B, T, 1)
    """
    return attn_weights.squeeze(-1)


def get_important_timesteps(attn_weights, k=5):
    """
    attn_weights: (T,)
    """
    indices = np.argsort(attn_weights)[::-1][:k]
    return indices

def generate_rule_based_explanation(feature_error, feature_names, threshold=0.01):
    """
    feature_error: numpy array (F,)
    """

    rules_triggered = []

    sensor_dict = dict(zip(feature_names, feature_error))

    # General rule: high deviation
    for sensor, value in sensor_dict.items():
        if value > threshold:
            rules_triggered.append(f"{sensor} shows high deviation → possible anomaly")

    # Specific rules (customize for SWaT)
    if "FIT101" in sensor_dict and sensor_dict["FIT101"] > threshold:
        rules_triggered.append("Flow sensor FIT101 abnormal → possible flow attack")

    if "MV101" in sensor_dict and sensor_dict["MV101"] > threshold:
        rules_triggered.append("Valve MV101 abnormal → possible actuator issue")

    # Combined rule
    if ("FIT101" in sensor_dict and "MV101" in sensor_dict):
        if sensor_dict["FIT101"] > threshold and sensor_dict["MV101"] > threshold:
            rules_triggered.append("Flow + Valve both abnormal → coordinated attack suspected")

    return rules_triggered

import numpy as np


# =========================
# TOP-K SENSOR EXTRACTION
# =========================
def get_top_k_sensors(sensor_errors, feature_names, k=3):
    """
    sensor_errors: (F,) numpy array
    """
    idx = np.argsort(sensor_errors)[::-1][:k]  # highest first
    return [feature_names[i] for i in idx]


# =========================
# SENSOR TYPE DETECTION
# =========================
def get_sensor_type(name):
    if name.startswith("FIT"):
        return "Flow"
    elif name.startswith("LIT"):
        return "Level"
    elif name.startswith("PIT") or name.startswith("DPIT"):
        return "Pressure"
    elif name.startswith("AIT"):
        return "Analyzer"
    elif name.startswith("MV"):
        return "Valve"
    elif name.startswith("P"):
        return "Pump"
    return "Unknown"


# =========================
# RULE-BASED THREAT MAPPING (IMPROVED)
# =========================
def map_to_threat(top_features):
    types = [get_sensor_type(f) for f in top_features]

    # --- Actuator attack ---
    if "Valve" in types or "Pump" in types:
        return "Actuator Manipulation Attack"

    # --- Sensor spoofing ---
    if ("Flow" in types or "Pressure" in types or "Level" in types) and "Analyzer" in types:
        return "Sensor Spoofing / Data Injection"

    # --- Flow + Pressure inconsistency ---
    if "Flow" in types and "Pressure" in types:
        return "Flow-Pressure Inconsistency Attack"

    # --- Analyzer anomaly ---
    if "Analyzer" in types:
        return "Chemical / Analyzer Manipulation"

    return "Multi-Sensor Complex Attack"