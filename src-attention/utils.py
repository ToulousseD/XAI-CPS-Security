
import matplotlib.pyplot as plt


def plot_errors(errors, threshold):
    plt.figure(figsize=(12, 5))
    plt.plot(errors, label="Reconstruction Error")
    plt.axhline(threshold, color="red", linestyle="--", label="Threshold")
    plt.legend()
    plt.title("Anomaly Detection")
    plt.show()


def plot_feature_importance(feature_names, values):
    plt.figure(figsize=(10, 5))
    plt.bar(feature_names, values)
    plt.xticks(rotation=90)
    plt.title("Feature Importance")
    plt.show()


def plot_attention(attn_weights):
    plt.figure(figsize=(10, 4))
    plt.plot(attn_weights)
    plt.title("Attention Weights")
    plt.show()