import numpy as np
import os
from pathlib import Path
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent
PROCESSED_DIR = PROJECT_ROOT / 'data' / 'processed'
MODEL_DIR = PROJECT_ROOT / 'models'
MODEL_DIR.mkdir(parents=True, exist_ok=True)

# Device
device = torch.device('cpu')
print(f"Using device: {device}")

# Load data
print("\nLoading processed data...")
X_train = np.load(PROCESSED_DIR / 'X_train.npy')
X_test = np.load(PROCESSED_DIR / 'X_test.npy')

print(f"X_train shape: {X_train.shape}")
print(f"X_test shape:  {X_test.shape}")

# Convert to PyTorch tensors
X_train_tensor = torch.FloatTensor(X_train).to(device)
X_test_tensor = torch.FloatTensor(X_test).to(device)

# DataLoader for batching
batch_size = 64
train_dataset = TensorDataset(X_train_tensor, X_train_tensor)
train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)

# Model parameters
SEQ_LENGTH = X_train.shape[1]   # 50
N_CHANNELS = X_train.shape[2]   # 25
HIDDEN_DIM = 32

# LSTM Autoencoder
class LSTMAutoencoder(nn.Module):
    def __init__(self, seq_len, n_features, hidden_dim=32):
        super(LSTMAutoencoder, self).__init__()
        self.seq_len = seq_len
        self.n_features = n_features
        self.hidden_dim = hidden_dim

        # Encoder
        self.encoder = nn.LSTM(
            input_size=n_features,
            hidden_size=hidden_dim,
            batch_first=True
        )

        # Decoder
        self.decoder = nn.LSTM(
            input_size=hidden_dim,
            hidden_size=hidden_dim,
            batch_first=True
        )

        self.output_layer = nn.Linear(hidden_dim, n_features)

    def forward(self, x):
        # x: (batch, seq_len, n_features)
        # Encoder
        _, (hidden, _) = self.encoder(x)
        # hidden: (1, batch, hidden_dim)

        # Repeat hidden state for each time step
        hidden_repeated = hidden.repeat(self.seq_len, 1, 1)  # (seq_len, batch, hidden_dim)
        hidden_repeated = hidden_repeated.permute(1, 0, 2)   # (batch, seq_len, hidden_dim)

        # Decoder
        decoded, _ = self.decoder(hidden_repeated)
        # decoded: (batch, seq_len, hidden_dim)

        # Output layer
        output = self.output_layer(decoded)  # (batch, seq_len, n_features)
        return output

model = LSTMAutoencoder(SEQ_LENGTH, N_CHANNELS, HIDDEN_DIM).to(device)
print(f"\nModel architecture:\n{model}")

# Loss and optimizer
criterion = nn.MSELoss()
optimizer = optim.Adam(model.parameters(), lr=0.001)

# Training
print(f"\nTraining on CPU (this may take a few minutes)...")
num_epochs = 30
model.train()

for epoch in range(num_epochs):
    total_loss = 0
    for batch_x, batch_y in train_loader:
        batch_x = batch_x.to(device)
        batch_y = batch_y.to(device)

        optimizer.zero_grad()
        output = model(batch_x)
        loss = criterion(output, batch_y)
        loss.backward()
        optimizer.step()

        total_loss += loss.item()

    avg_loss = total_loss / len(train_loader)

    if (epoch + 1) % 5 == 0 or epoch == 0:
        print(f"  Epoch [{epoch+1}/{num_epochs}], Loss: {avg_loss:.6f}")

# Save model
model_path = MODEL_DIR / 'lstm_autoencoder.pth'
torch.save(model.state_dict(), model_path)
print(f"\n✅ Model saved to {model_path}")

# Compute reconstruction error on training set
print("\nComputing reconstruction errors on training set...")
model.eval()
with torch.no_grad():
    train_pred = model(X_train_tensor)
    train_mse = torch.mean((X_train_tensor - train_pred) ** 2, dim=(1, 2)).cpu().numpy()

print(f"Train reconstruction error - Mean: {train_mse.mean():.6f}, Std: {train_mse.std():.6f}")

# Set anomaly threshold
threshold = train_mse.mean() + 3 * train_mse.std()
print(f"Anomaly threshold: {threshold:.6f}")

np.save(MODEL_DIR / 'threshold.npy', np.array([threshold]))

# Evaluate on test set
print("\nEvaluating on test set...")
with torch.no_grad():
    test_pred = model(X_test_tensor)
    test_mse = torch.mean((X_test_tensor - test_pred) ** 2, dim=(1, 2)).cpu().numpy()

anomalies_detected = np.sum(test_mse > threshold)
print(f"\nTest set evaluation:")
print(f"  Test sequences: {len(test_mse)}")
print(f"  Anomalies detected: {anomalies_detected}")
print(f"  Anomaly rate: {anomalies_detected / len(test_mse) * 100:.2f}%")

print("\n🎉 Training complete! Your model is ready.")