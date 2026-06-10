import torch
import numpy as np

from config import *
from preprocessing import load_data, transform_scaler, create_sequences_generator
from model import LSTMAutoencoderAttention


# =========================================================
# PGD ATTACK ENGINE
# =========================================================
class SmartAttacker:
    def __init__(self, model):
        self.model = model.to(DEVICE)
        self.model.eval()

    def pgd_evasion(self, sequence, epsilon=0.02, steps=20):
        x = torch.tensor(sequence, dtype=torch.float32).to(DEVICE)

        if x.dim() == 2:
            x = x.unsqueeze(0)

        adv = x.clone().detach()

        for _ in range(steps):
            adv.requires_grad = True

            outputs, _ = self.model(adv)
            loss = torch.mean((adv - outputs) ** 2)

            self.model.zero_grad()
            loss.backward()

            # Move towards LOWER error → evasion
            adv = adv - epsilon * adv.grad.sign()

            adv = torch.clamp(adv, 0, 1).detach()

        return adv.cpu().numpy()


# =========================================================
# RECONSTRUCTION ERROR FUNCTION
# =========================================================
def compute_error(model, sequence):
    model.eval()

    with torch.no_grad():
        seq = torch.tensor(sequence, dtype=torch.float32).to(DEVICE)

        if seq.dim() == 2:
            seq = seq.unsqueeze(0)

        outputs, _ = model(seq)
        error = torch.mean((seq - outputs) ** 2).item()

    return error


# =========================================================
# MAIN ROBUSTNESS TEST
# =========================================================

def run_adversarial_test():
    print("=" * 60)
    print("  STEP — ADVERSARIAL ROBUSTNESS TEST")
    print("=" * 60)

    # =========================
    # LOAD MODEL
    # =========================
    print("Loading model...")

    normal_df = load_data(NORMAL_DATA_PATH)
    normal_scaled = transform_scaler(normal_df)

    n_features = normal_scaled.shape[1]

    model = LSTMAutoencoderAttention(n_features).to(DEVICE)
    model.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE))
    model.eval()

    # =========================
    # COMPUTE THRESHOLD
    # =========================
    print("Computing threshold...")

    normal_gen = create_sequences_generator(normal_scaled, SEQUENCE_LENGTH)

    errors = []

    with torch.no_grad():
        for batch in normal_gen:
            batch = torch.tensor(batch, dtype=torch.float32).to(DEVICE)

            outputs, _ = model(batch)
            loss = torch.mean((outputs - batch) ** 2, dim=(1, 2))

            errors.extend(loss.cpu().numpy())

    threshold = np.percentile(errors, 95)

    print(f"Threshold: {threshold:.6f}")

    # =========================
    # LOAD ATTACK SAMPLE
    # =========================
    attack_df = load_data(ATTACK_DATA_PATH)
    attack_scaled = transform_scaler(attack_df)

    attack_gen = create_sequences_generator(attack_scaled, SEQUENCE_LENGTH)

    sample_batch = next(attack_gen)
    sample = sample_batch[0]

    # =========================
    # ORIGINAL ERROR
    # =========================
    original_error = compute_error(model, sample)

    print(f"\nOriginal Reconstruction Error: {original_error:.6f}")

    # =========================
    # ADVERSARIAL SWEEP
    # =========================
    attacker = SmartAttacker(model)

    epsilons = [0.01, 0.03, 0.05, 0.1]

    print("\n" + "=" * 60)
    print("  ADVERSARIAL SWEEP RESULTS")
    print("=" * 60)

    for eps in epsilons:
        adv_sample = attacker.pgd_evasion(sample, epsilon=eps)
        adv_error = compute_error(model, adv_sample)

        print(f"\nε = {eps}")
        print(f"Adversarial Error: {adv_error:.6f}")

        if adv_error < threshold:
            print("⚠️ Evasion Successful → Model Fooled")
        else:
            print("✅ Detection Holds → Model Robust")


# =========================================================
# RUN
# =========================================================
if __name__ == "__main__":
    run_adversarial_test()