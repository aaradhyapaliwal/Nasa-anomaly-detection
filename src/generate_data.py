import pandas as pd
import numpy as np
import os
import ast
from pathlib import Path

# Get the directory where this script is located
SCRIPT_DIR = Path(__file__).resolve().parent
# Go up one level to project root
PROJECT_ROOT = SCRIPT_DIR.parent
# Construct path to labeled_anomalies.csv in data/raw/
LABELED_ANOMALIES_PATH = PROJECT_ROOT / 'data' / 'raw' / 'labeled_anomalies.csv'
OUTPUT_DIR = PROJECT_ROOT / 'data' / 'raw' / 'telemetry'
os.makedirs(OUTPUT_DIR, exist_ok=True)

def generate_telemetry(num_values, anomaly_sequences, n_channels=25, seed=42):
    np.random.seed(seed)
    t = np.arange(num_values)

    data = np.zeros((num_values, n_channels))
    for ch in range(n_channels):
        freq = 0.01 + ch * 0.001
        amp = 1.0 + 0.1 * ch
        data[:, ch] = amp * np.sin(2 * np.pi * freq * t) + 0.5 * np.random.randn(num_values)

    if anomaly_sequences:
        for start, end in anomaly_sequences:
            start = max(0, start)
            end = min(num_values, end)
            affected_channels = np.random.choice(n_channels, size=max(1, n_channels // 3), replace=False)
            for ch in affected_channels:
                data[start:end, ch] += 3.0 + 2.0 * np.random.randn(end - start)

    return data

def main():
    if not LABELED_ANOMALIES_PATH.exists():
        print(f"❌ ERROR: Could not find {LABELED_ANOMALIES_PATH}")
        print("Please copy labeled_anomalies.csv into the data/raw folder first.")
        return

    df = pd.read_csv(LABELED_ANOMALIES_PATH)
    print(f"✅ Loaded {len(df)} channel entries from labeled_anomalies.csv\n")

    starter_channels = df.head(5)

    for _, row in starter_channels.iterrows():
        chan_id = row['chan_id']
        spacecraft = row['spacecraft']
        num_values = int(row['num_values'])

        try:
            anomaly_sequences = ast.literal_eval(row['anomaly_sequences'])
        except:
            anomaly_sequences = []

        print(f"Generating {chan_id} ({spacecraft}): {num_values} steps, {len(anomaly_sequences)} anomaly regions")

        data = generate_telemetry(num_values, anomaly_sequences, n_channels=25)

        cols = [f'value_{i}' for i in range(25)]
        df_out = pd.DataFrame(data, columns=cols)
        df_out.insert(0, 'timestamp', range(num_values))

        out_path = OUTPUT_DIR / f'{chan_id}.csv'
        df_out.to_csv(out_path, index=False)
        print(f"  Saved -> {out_path}\n")

if __name__ == '__main__':
    main()