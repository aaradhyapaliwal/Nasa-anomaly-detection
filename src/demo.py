import argparse
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
import pandas as pd

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent
MODEL_PATH = PROJECT_ROOT / "models" / "lstm_autoencoder.pth"
THRESHOLD_PATH = PROJECT_ROOT / "models" / "threshold.npy"

SEQ_LEN = 50
N_FEATURES = 25

class LSTMAutoencoder(nn.Module):
    def __init__(self, seq_len, n_features, hidden_dim=32):
        super().__init__()
        self.seq_len = seq_len
        self.n_features = n_features
        self.hidden_dim = hidden_dim
        self.encoder = nn.LSTM(n_features, hidden_dim, batch_first=True)
        self.decoder = nn.LSTM(hidden_dim, hidden_dim, batch_first=True)
        self.output_layer = nn.Linear(hidden_dim, n_features)

    def forward(self, x):
        _, (hidden, _) = self.encoder(x)
        hidden_rep = hidden.repeat(self.seq_len, 1, 1).permute(1, 0, 2)
        decoded, _ = self.decoder(hidden_rep)
        return self.output_layer(decoded)

def load_model():
    model = LSTMAutoencoder(SEQ_LEN, N_FEATURES, hidden_dim=32)
    model.load_state_dict(torch.load(MODEL_PATH, map_location="cpu"))
    model.eval()
    threshold = float(np.load(THRESHOLD_PATH)[0])
    return model, threshold

def load_data(file_path):
    df = pd.read_csv(file_path)
    # Drop timestamp if exists, keep only value_* columns
    cols = [c for c in df.columns if c.startswith("value_")]
    if len(cols) < 25:
        cols = [c for c in df.columns if c != "timestamp"]
    data = df[cols].values.astype(np.float32)
    if data.shape[1] != N_FEATURES:
        raise SystemExit(
            f"❌ Expected {N_FEATURES} feature columns, got {data.shape[1]}. "
            f"Columns found: {cols[:5]}{'...' if len(cols) > 5 else ''}"
        )
    return data

def normalize(data):
    mean = data.mean(axis=0, keepdims=True)
    std = data.std(axis=0, keepdims=True)
    std[std == 0] = 1.0
    return (data - mean) / std

def main():
    parser = argparse.ArgumentParser(description="Detect anomalies in telemetry")
    parser.add_argument("file", help="Path to telemetry CSV file")
    parser.add_argument("--verbose", action="store_true", help="Show details")
    args = parser.parse_args()

    model, threshold = load_model()
    data = load_data(args.file)
    if data.shape[0] < SEQ_LEN:
        print(f"❌ Need at least {SEQ_LEN} time steps, got {data.shape[0]}")
        return

    data = normalize(data)
    # Build (n_windows, SEQ_LEN, N_FEATURES) as ONE numpy array (fast, no warning)
    windows = np.array(
        [data[i:i+SEQ_LEN] for i in range(len(data) - SEQ_LEN + 1)],
        dtype=np.float32,
    )
    X = torch.from_numpy(windows)  # already 3D: (N, 50, 25)

    with torch.no_grad():
        pred = model(X)
        err = torch.mean((X - pred) ** 2, dim=(1, 2)).numpy()

    flags = err > threshold
    n_anomalies = flags.sum()

    if args.verbose:
        print(f"Total windows: {len(err)}")
        print(f"Anomalies detected: {n_anomalies}")

    if n_anomalies == 0:
        print("✅ NORMAL: No anomalies detected")
    else:
        print(f"🚨 ANOMALY DETECTED: {n_anomalies} out of {len(err)} windows flagged")
        print(f"  Threshold = {threshold:.4f}")
        print(f"  Peak error = {err.max():.4f}")

if __name__ == "__main__":
    main()