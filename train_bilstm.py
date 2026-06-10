# ==========================================================
# BILSTM TRAINING WITH ITERATIVE REFINEMENT
# ==========================================================

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
import matplotlib.pyplot as plt
import os
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))

# ==========================================================
# 1) DEVICE
# ==========================================================
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
print("Training on:", DEVICE)

# ==========================================================
# 2) DATASET CLASS
# ==========================================================
class SequenceDataset(Dataset):
    def __init__(self, X, Y):
        self.X = torch.tensor(X, dtype=torch.float32)
        self.Y = torch.tensor(Y, dtype=torch.float32)

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        return self.X[idx], self.Y[idx]

# ==========================================================
# 3) BiLSTM MODEL  (input_dim += error feedback channels)
# ==========================================================
class BiLSTMModel(nn.Module):
    def __init__(self, input_dim=3, hidden_dim=128, num_layers=2, output_dim=4):
        super().__init__()

        # ---- we extend input with error feedback ----
        self.core_input_dim = input_dim
        self.feedback_dim = output_dim
        final_input_dim = input_dim + output_dim

        self.input_dim = final_input_dim
        self.output_dim = output_dim
        self.hidden_dim = hidden_dim

        self.bilstm = nn.LSTM(
            input_size=final_input_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=True
        )

        self.fc = nn.Sequential(
            nn.Linear(hidden_dim * 2, 128),
            nn.ReLU(),
            nn.Linear(128, output_dim)
        )

    def forward(self, x):
        lstm_out, _ = self.bilstm(x)
        last = lstm_out[:, -1, :]
        out = self.fc(last)
        return out


# ==========================================================
# 4) LOAD DATA
# ==========================================================
print("Loading data…")

X_train = np.load(os.path.join(SCRIPT_DIR, "X_train.npy"))
Y_train = np.load(os.path.join(SCRIPT_DIR, "Y_train.npy"))
X_test  = np.load(os.path.join(SCRIPT_DIR, "X_test.npy"))
Y_test  = np.load(os.path.join(SCRIPT_DIR, "Y_test.npy"))

print("Train shape:", X_train.shape)
print("Test shape:", X_test.shape)

# ==========================================================
# 5) DATALOADERS
# ==========================================================
train_loader = DataLoader(SequenceDataset(X_train, Y_train), batch_size=64, shuffle=True)
test_loader  = DataLoader(SequenceDataset(X_test, Y_test), batch_size=64, shuffle=False)

# ==========================================================
# 6) MODEL + LOSS + OPTIMIZER
# ==========================================================
model = BiLSTMModel(
    input_dim=X_train.shape[2],
    hidden_dim=128,
    num_layers=2,
    output_dim=Y_train.shape[1]
).to(DEVICE)

criterion = nn.SmoothL1Loss(beta=0.5)
optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
    optimizer, mode='min', patience=5, factor=0.5, min_lr=1e-6
)

# ==========================================================
# 7) TRAINING PARAMETERS
# ==========================================================
PRED_STEPS = 5               # iterative refinement depth
SEQ_LEN = X_train.shape[1]
EPOCHS = 80

train_losses = []
test_losses = []

# ==========================================================
# 8) TRAINING LOOP - iterative refinement
# ==========================================================
for epoch in range(EPOCHS):

    model.train()
    total_loss = 0

    for Xb, Yb in train_loader:
        Xb = Xb.to(DEVICE)           # (B, T, 3)
        Yb = Yb.to(DEVICE)           # (B, 4)

        optimizer.zero_grad()

        # INITIAL: no error → zeros
        error_feedback = torch.zeros((Xb.shape[0], model.feedback_dim), device=DEVICE)

        preds = []
        for step in range(PRED_STEPS):
            # replicate error across sequence length
            error_rep = error_feedback.unsqueeze(1).repeat(1, SEQ_LEN, 1)

            # concat original features + error channels
            X_input = torch.cat([Xb, error_rep], dim=2)

            # predict
            y = model(X_input)
            preds.append(y)

            # compute new error for next iteration
            error_feedback = (Yb - y)

        preds = torch.stack(preds, dim=1)  # (B, K, out)

        # Loss ONLY supervises the last refined prediction
        loss = criterion(preds[:, -1], Yb)

        loss.backward()
        optimizer.step()
        total_loss += loss.item()

    avg_train = total_loss / len(train_loader)
    train_losses.append(avg_train)

    # -------------------------- TEST -----------------------
    model.eval()
    total_test = 0
    with torch.no_grad():
        for Xb, Yb in test_loader:
            Xb = Xb.to(DEVICE)
            Yb = Yb.to(DEVICE)

            error_feedback = torch.zeros((Xb.shape[0], model.feedback_dim), device=DEVICE)

            for step in range(PRED_STEPS):
                error_rep = error_feedback.unsqueeze(1).repeat(1, SEQ_LEN, 1)
                X_input = torch.cat([Xb, error_rep], dim=2)
                y = model(X_input)
                error_feedback = (Yb - y)

            total_test += criterion(y, Yb).item()

    avg_test = total_test / len(test_loader)
    test_losses.append(avg_test)

    scheduler.step(avg_test)

    print(f"Epoch {epoch+1}/{EPOCHS} | Train={avg_train:.6f} | Test={avg_test:.6f}")

# ==========================================================
# 9) SAVE MODEL
# ==========================================================
torch.save(
    model.state_dict(),
    os.path.join(SCRIPT_DIR, "bilstm_model.pth")
)

print("\nModel saved as bilstm_model.pth")

# ==========================================================
# 10) LOSS PLOT (guard for non-GUI env)
# ==========================================================
try:
    plt.figure(figsize=(8,5))
    plt.plot(train_losses, label="Train")
    plt.plot(test_losses, label="Test")
    plt.title("Training Loss (Iterative Refinement)")
    plt.grid()
    plt.legend()
    plt.show()
except:
    print("Plot skipped (no GUI backend available).")
