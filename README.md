# NASA Spacecraft Telemetry Anomaly Detection

A lightweight, end‑to‑end machine‑learning pipeline that detects anomalies in spacecraft telemetry using an **LSTM Autoencoder**.
The project is beginner‑friendly, runs on a laptop CPU, and is ready to showcase on a résumé.

## 📌 Overview

- **Goal** – Detect anomalous time‑series windows in spacecraft telemetry (e.g., telemetry from P‑1, S‑1, E‑1, …).
- **Approach** – Train an LSTM Autoencoder on “normal” data, then flag any window whose reconstruction error exceeds a learned threshold.
- **Why it’s résumé‑ready** – End‑to‑end ML pipeline (data generation → model training → inference) with a simple command‑line demo, plus a clean GitHub repo ready for recruiters.

## 📂 Project Structure

nasa-anomaly-detection/
│
├─ .gitignore                # files/folders ignored by Git
├─ .gitattributes            # LFS tracking for large .npy files
├─ README.md                 # ← you are reading it
├─ requirements.txt          # Python dependencies
├─ .gitignore                # (already in repo)
│
├─ data/
│   └─ raw/
│       └─ telemetry/        # synthetic telemetry CSVs (not tracked)
│
├─ models/
│   ├─ lstm_autoencoder.pth  # trained LSTM weights (≈ 1 MB)
│   └─ threshold.npy         # anomaly threshold (≈ 100 KB)
│
├─ data/processed/           # NOT tracked – generated on‑the‑fly
│   ├─ X_train.npy
│   └─ X_test.npy
│
├─ src/
│   ├─ demo.py               # CLI entry point (demo script)
│   ├─ generate_data.py      # creates synthetic telemetry from CSV
│   ├─ preprocess.py         # normalizes data & creates sliding windows
│   ├─ train_model.py        # trains the LSTM Autoencoder
│   ├─ visualize.py          # optional plotting utilities
│   └─ check_data.py         # helper for data validation
│
└─ .gitignore                # prevents large files from being committed

---

## 🚀 Getting Started

### 1️⃣ Clone the repository

```bash
git clone https://github.com/<your‑username>/Nasa-anomaly-detection.git
cd nasa-anomaly-detection

2️⃣ Set up a Python virtual environment

python -m venv .venv               # create venv
.\.venv\Scripts\activate           # activate (PowerShell/Windows)
# .\.venv\Scripts\activate          # (bash/macOS/Linux)

3️⃣ Install Python dependencies

pip install -r requirements.txt
Note: The requirements.txt contains torch, numpy, pandas, pandas, scikit-learn, and matplotlib.

4️⃣ (Optional) Train the model yourself

If you want to retrain or fine‑tune the model:
python src/train_model.py

The trained model (models/lstm_autoencoder.pth) and threshold (models/threshold.npy) are already provided in the repo, so training is optional.

🛠️ Running the Demo

The main entry point is src/demo.py. It reads a CSV file with 25 sensor columns (value_0 … value_24) and prints whether anomalies are detected.

# Example: run on the normal‑ish P‑1 file
python src/demo.py data/raw/telemetry/P-1.csv
# Verbose mode (shows per‑window counts)
python src/demo.py data/raw/telemetry/P-1.csv --verbose

Sample output

Model loaded. Anomaly threshold = 1.0986
File: data/raw/telemetry/P-1.csv
Timesteps: 14000, channels: 25
Windows analysed: 13951

====================================================
RESULT: ANOMALY DETECTED — 603 out of 13951 windows flagged (4.3%)
  Threshold = 1.0986
  Peak error = 2.5089
====================================================

- 0 flagged windows → ✅ NORMAL (no anomalies)
- >0 flagged windows → 🚨 ANOMALY DETECTED (shows count, threshold, and peak error)

📊 Example Results

┌────────────────────────┬─────────────────┬────────────┬────────────┐
│          File          │ Flagged Windows │ % of total │ Peak error │
├────────────────────────┼─────────────────┼────────────┼────────────┤
│ P-1.csv (normal‑ish)   │ 603             │ 4.3 %      │ 2.51       │
├────────────────────────┼─────────────────┼────────────┼────────────┤
│ E-3.csv (domain shift) │ 1587            │ 11.4 %     │ 3.43       │
├────────────────────────┼─────────────────┼────────────┼────────────┤
│ clean synthetic file   │ 0               │ 0 %        │ 0.20       │
└────────────────────────┴─────────────────┴────────────┴────────────┘

These numbers show the model’s sensitivity to the “domain‑shift” band (≈ 3300‑4900 timesteps) that appears in the E‑3 data.

📊 Visualization (optional)

If you want to see the reconstruction error over time:

python src/visualize.py data/raw/telemetry/P-1.csv
The script saves a PNG (results/reconstruction_error.png) that shows:

- Blue line – reconstruction error per window
- Red line – anomaly threshold (≈ 1.0986)
- Red spikes – windows flagged as anomalies

![Demo Output 1](results/reconstruction_error.png)
![Demo Output 2](results/error_histogram.png)
![Demo Output 3](results/normal_vs_anomalous.png)

🛠️ Technologies & Dependencies

┌───────────────────┬──────────────────────────────┐
│     Category      │        Tool / Library        │
├───────────────────┼──────────────────────────────┤
│ Language          │ Python 3.11+                 │
├───────────────────┼──────────────────────────────┤
│ ML Framework      │ PyTorch (CPU‑only)           │
├───────────────────┼──────────────────────────────┤
│ Data handling     │ pandas, numpy                │
├───────────────────┼──────────────────────────────┤
│ Plotting          │ matplotlib                   │
├───────────────────┼──────────────────────────────┤
│ LFS (large files) │ Git LFS (tracks *.npy files) │
├───────────────────┼──────────────────────────────┤
│ Version control   │ Git                          │
└───────────────────┴──────────────────────────────┘

---

📄 License

This project is released under the MIT License – feel free to use, modify, and distribute it in your own projects or résumé portfolio.
