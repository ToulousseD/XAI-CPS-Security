import torch
import torch.nn as nn


class LSTMAutoencoderAttention(nn.Module):
    def __init__(self, n_features, hidden_dim=128, num_layers=2):
        super().__init__()

        self.hidden_dim = hidden_dim

        # =========================
        # ENCODER
        # =========================
        self.encoder = nn.LSTM(
            input_size=n_features,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True
        )

        # =========================
        # ATTENTION (time-wise)
        # =========================
        self.attention = nn.Linear(hidden_dim, 1)

        # =========================
        # DECODER
        # =========================
        self.decoder = nn.LSTM(
            input_size=hidden_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True
        )

        # =========================
        # OUTPUT LAYER
        # =========================
        self.output_layer = nn.Linear(hidden_dim, n_features)

    def forward(self, x):
        # x: (B, T, F)

        # ===== ENCODER =====
        encoded, _ = self.encoder(x)  # (B, T, H)

        # ===== ATTENTION =====
        attn_scores = self.attention(encoded)  # (B, T, 1)
        attn_weights = torch.softmax(attn_scores, dim=1)  # normalize over time

        # Apply attention (element-wise weighting)
        context = encoded * attn_weights  # (B, T, H)

        # ===== DECODER =====
        decoded, _ = self.decoder(context)  # (B, T, H)

        # ===== RECONSTRUCTION =====
        output = self.output_layer(decoded)  # (B, T, F)

        return output, attn_weights