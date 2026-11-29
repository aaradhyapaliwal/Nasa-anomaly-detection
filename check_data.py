import pandas as pd
import os

# Check the first few files
for file in ['P-1', 'S-1', 'E-1', 'E-2', 'E-3']:
    path = f'data/raw/telemetry/{file}.csv'
    if os.path.exists(path):
        df = pd.read_csv(path)
        print(f"✅ {file}.csv shape: {df.shape}")
        print(f"   Columns: {list(df.columns)[:5]}...{list(df.columns)[-2:]}\n")
    else:
        print(f"❌ {file}.csv not found")