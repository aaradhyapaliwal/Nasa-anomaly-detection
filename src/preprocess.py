import pandas as pd
import numpy as np
import os
from pathlib import Path
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent
TELEMETRY_DIR = PROJECT_ROOT / 'data' / 'raw' / 'telemetry'
PROCESSED_DIR = PROJECT_ROOT / 'data' / 'processed'
PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

def load_channel(filepath):
    """Load a single telemetry CSV."""
    df = pd.read_csv(filepath)
    # We ignore 'timestamp' for modeling, use all value_ columns
    feature_cols = [col for col in df.columns if col.startswith('value_')]
    data = df[feature_cols].values.astype(np.float32)
    return data, feature_cols

def create_sequences(data, seq_length=50):
    """
    Convert raw time series into sliding window sequences.

    data: (n_timesteps, n_channels)
    Returns: (n_sequences, seq_length, n_channels)
    """
    sequences = []
    for i in range(len(data) - seq_length):
        seq = data[i:i + seq_length]
        sequences.append(seq)
    return np.array(sequences, dtype=np.float32)

def main():
    # Parameters
    SEQ_LENGTH = 50       # LSTM looks at 50 time steps at once
    TRAIN_RATIO = 0.8     # 80% train, 20% test (chronological split)

    # Find all telemetry files
    telemetry_files = sorted(TELEMETRY_DIR.glob('*.csv'))
    print(f"Found {len(telemetry_files)} telemetry files:\n")

    all_train_sequences = []
    all_test_sequences = []

    for file_path in telemetry_files:
        chan_id = file_path.stem  # e.g., 'P-1'
        print(f"Processing {chan_id}...")

        # Load raw data
        data, feature_cols = load_channel(file_path)
        print(f"  Raw shape: {data.shape}")

        # Chronological split (train on earlier time, test on later time)
        split_idx = int(len(data) * TRAIN_RATIO)
        train_data = data[:split_idx]
        test_data = data[split_idx:]

        # Normalize: fit scaler on TRAIN data only, apply to both
        scaler = StandardScaler()
        train_scaled = scaler.fit_transform(train_data)
        test_scaled = scaler.transform(test_data)

        # Create sequences
        train_seqs = create_sequences(train_scaled, SEQ_LENGTH)
        test_seqs = create_sequences(test_scaled, SEQ_LENGTH)

        print(f"  Train sequences: {train_seqs.shape}")
        print(f"  Test sequences:  {test_seqs.shape}\n")

        all_train_sequences.append(train_seqs)
        all_test_sequences.append(test_seqs)

    # Combine all channels into one dataset
    X_train = np.concatenate(all_train_sequences, axis=0)
    X_test = np.concatenate(all_test_sequences, axis=0)

    print(f"=" * 50)
    print(f"FINAL DATASET SHAPES")
    print(f"X_train: {X_train.shape}  (sequences, time_steps, channels)")
    print(f"X_test:  {X_test.shape}")

    # Save processed data
    np.save(PROCESSED_DIR / 'X_train.npy', X_train)
    np.save(PROCESSED_DIR / 'X_test.npy', X_test)
    print(f"\n✅ Saved to {PROCESSED_DIR}")

if __name__ == '__main__':
    main()