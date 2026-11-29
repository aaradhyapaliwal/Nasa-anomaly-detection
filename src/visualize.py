import torch
import torch.nn as nn
import numpy as np
import os
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent
MODEL_DIR = PROJECT_ROOT / 'models'
MODEL_PATH = MODEL_DIR / 'lstm_autoencoder.pth'
THRESHOLD_PATH = MODEL_DIR / 'threshold.npy'

class LSTMAutoencoder(nn.Module):
    def __init__(self, seq_len, n_features, hidden_dim=32):
        super(LSTMAutoencoder, self).__init__()
        self.seq_len = seq_len
        self.n_features = n_features
        self.hidden_dim = hidden_dim

        self.encoder = nn.LSTM(
            input_size=n_features,
            hidden_size=hidden_dim,
            batch_first=True
        )

        self.decoder = nn.LSTM(
            input_size=hidden_dim,
            hidden_size=hidden_dim,
            batch_first=True
        )

        self.output_layer = nn.Linear(hidden_dim, n_features)

    def forward(self, x):
        _, (hidden, _) = self.encoder(x)
        hidden_repeated = hidden.repeat(self.seq_len, 1, 1).permute(1, 0, 2)
        decoded, _ = self.decoder(hidden_repeated)
        output = self.output_layer(decoded)
        return output

def main():
    # Load model and threshold
    model = LSTMAutoencoder(50, 25, 32).to('cpu')
    model.load_state_dict(torch.load(MODEL_PATH, map_location='cpu'))
    model.eval()

    threshold = np.load(THRESHOLD_PATH).item()
    print(f"Loaded anomaly threshold: {threshold:.6f}")

    # Load test data
    X_test = np.load(PROJECT_ROOT / 'data' / 'processed' / 'X_test.npy')
    print(f"Test data shape: {X_test.shape}")

    # Get predictions
    X_test_tensor = torch.FloatTensor(X_test).to('cpu')
    with torch.no_grad():
        pred = model(X_test_tensor)
        # FIX: reduce BOTH time (dim=1) and channel (dim=2) to get per-sequence error
        mse = torch.mean((X_test_tensor - pred) ** 2, dim=(1, 2)).numpy()

    anomalies = mse > threshold
    n_anomalies = np.sum(anomalies)
    print(f"Anomalies detected: {n_anomalies} / {len(mse)} ({n_anomalies/len(mse)*100:.2f}%)")

    # Create results folder
    (PROJECT_ROOT / 'results').mkdir(parents=True, exist_ok=True)

    # =====================
    # PLOT 1: Reconstruction error over time
    # =====================
    plt.figure(figsize=(14, 6))
    plt.plot(mse, label='Reconstruction Error per Sequence', color='steelblue', linewidth=1.5)
    plt.axhline(y=threshold, color='red', linestyle='--', linewidth=2, label='Anomaly Threshold')
    plt.fill_between(range(len(mse)), mse, threshold, where=anomalies, color='red', alpha=0.3, label='Detected Anomalies')
    plt.title('Spacecraft Telemetry Anomaly Detection — Reconstruction Error vs Threshold', fontsize=14)
    plt.xlabel('Sequence Index (Time)')
    plt.ylabel('MSE Reconstruction Error')
    plt.legend(loc='upper right')
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(PROJECT_ROOT / 'results' / 'reconstruction_error.png', dpi=150)
    print("✅ Saved: results/reconstruction_error.png")
    plt.show()

    # =====================
    # PLOT 2: Histogram of errors
    # =====================
    plt.figure(figsize=(10, 6))
    plt.hist(mse, bins=50, color='steelblue', alpha=0.7, edgecolor='black')
    plt.axvline(x=threshold, color='red', linestyle='--', linewidth=2, label=f'Threshold = {threshold:.4f}')
    plt.title('Distribution of Reconstruction Errors (Test Set)', fontsize=14)
    plt.xlabel('MSE Reconstruction Error')
    plt.ylabel('Number of Sequences')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(PROJECT_ROOT / 'results' / 'error_histogram.png', dpi=150)
    print("✅ Saved: results/error_histogram.png")
    plt.show()

    # =====================
    # PLOT 3: Normal vs Anomalous sequence reconstruction
    # =====================
    normal_idx = np.where(~anomalies)[0][0] if np.any(~anomalies) else None
    anomaly_idx = np.where(anomalies)[0][0] if np.any(anomalies) else None

    if normal_idx is not None and anomaly_idx is not None:
        fig, axes = plt.subplots(2, 1, figsize=(14, 10))

        # Normal sequence
        axes[0].plot(X_test[normal_idx, :, 0], label='Original (Channel 0)', color='steelblue', linewidth=2)
        axes[0].plot(pred[normal_idx, :, 0].numpy(), label='Reconstructed', color='orange', linestyle='--', linewidth=2)
        axes[0].set_title(f'Normal Sequence (MSE: {mse[normal_idx]:.4f})', fontsize=13)
        axes[0].legend()
        axes[0].grid(True, alpha=0.3)

        # Anomalous sequence
        axes[1].plot(X_test[anomaly_idx, :, 0], label='Original (Channel 0)', color='steelblue', linewidth=2)
        axes[1].plot(pred[anomaly_idx, :, 0].numpy(), label='Reconstructed', color='orange', linestyle='--', linewidth=2)
        axes[1].set_title(f'Anomalous Sequence (MSE: {mse[anomaly_idx]:.4f})', fontsize=13)
        axes[1].legend()
        axes[1].grid(True, alpha=0.3)

        plt.suptitle('Original vs Reconstructed Telemetry (Channel value_0)', fontsize=15, y=1.02)
        plt.tight_layout()
        plt.savefig(PROJECT_ROOT / 'results' / 'normal_vs_anomalous.png', dpi=150)
        print("✅ Saved: results/normal_vs_anomalous.png")
        plt.show()

    print("\n🎉 Visualization complete! Check the 'results' folder.")

if __name__ == '__main__':
    main()