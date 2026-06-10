# ==========================================================
# ANTENNA PREDICTION
# Loads trained BiLSTM (input=4, output=5 → LSTM input=9)
# Prompts user for antenna parameters
# Predicts element-per-ring (5 values)
# Plots radiation pattern + structure
# ==========================================================

import numpy as np
import torch
import torch.nn as nn
import matplotlib.pyplot as plt
from scipy.signal import find_peaks
import os
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))

# ==========================================================
# DEVICE
# ==========================================================
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
print("Running on:", DEVICE)

# ==========================================================
# BILSTM ARCHITECTURE
# ==========================================================
class BiLSTMModel(nn.Module):
    def __init__(self, input_dim=4, hidden_dim=128, num_layers=2, output_dim=5):
        super().__init__()

        self.core_input_dim = input_dim
        self.feedback_dim = output_dim

        final_input_dim = input_dim + output_dim    # = 9

        self.input_dim = final_input_dim
        self.output_dim = output_dim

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
        return self.fc(last)

# ==========================================================
# MODEL LOAD
# ==========================================================
model = BiLSTMModel(input_dim=4, output_dim=5).to(DEVICE)

STATE_PATH = os.path.join(SCRIPT_DIR, "bilstm_model.pth")

if not os.path.exists(STATE_PATH):
    raise SystemExit("\nERROR: bilstm_model.pth not found.")

state = torch.load(STATE_PATH, map_location=DEVICE)
model.load_state_dict(state)
print("Model loaded successfully.\n")

# ==========================================================
# SEQUENCE LENGTH
# ==========================================================
SEQ_LEN = 30

# ==========================================================
# USER INPUT
# ==========================================================
print("Enter antenna performance parameters:")
try:
    g_main = float(input("Main lobe gain (dB): "))
    ssl = float(input("True side-lobe gain (dB): "))
    hpbw = float(input("HPBW (degrees): "))
    theta0deg = float(input("theta0 (degrees): "))
except:
    raise SystemExit("Invalid numeric input.")

user_feat = np.array([g_main, ssl, hpbw, theta0deg], dtype=np.float32)  # shape (4,)

# Build model input (NO AUTO-INFERENCE)
X_user = np.tile(user_feat, (SEQ_LEN, 1))     # (seq_len, 4)
X_user = torch.tensor(X_user, dtype=torch.float32).unsqueeze(0).to(DEVICE)

# ==========================================================
# PREDICTION - FIRST STEP ONLY
# (Because this script is single-shot prediction)
# ==========================================================
with torch.no_grad():

    # zero feedback (shape = (1,5))
    fb = torch.zeros((1, 5), device=DEVICE)
    fb_rep = fb.unsqueeze(1).repeat(1, SEQ_LEN, 1)  # (1,30,5)

    x_in = torch.cat([X_user, fb_rep], dim=2)       # (1,30,9)

    pred = model(x_in).cpu().numpy().flatten()

# Decode architecture
elements_pred = np.maximum(pred, 0)
elements_pred = np.round(elements_pred).astype(int)

print("\nPredicted elements per ring:", elements_pred)

# ==========================================================
# ANTENNA SIMULATION
# ==========================================================

lambda0 = 1
k = 2 * np.pi / lambda0
theta0 = np.deg2rad(theta0deg)
phi0 = 0
theta = np.linspace(0, 2*np.pi, 720)
theta_deg = np.rad2deg(theta)

r0 = 0.5
delta_r = 0.5
max_rings = len(elements_pred)

def compute_AF(elems):
    rings = max_rings
    radii = r0 + delta_r*np.arange(rings)
    AF = np.zeros_like(theta, dtype=complex)

    for r in range(rings):
        N = elems[r]
        if N == 0: continue
        ang = 2*np.pi*np.arange(N)/N
        a = radii[r]

        for phi_n in ang:
            phase = k*a*(np.sin(theta)*np.cos(phi0-phi_n) -
                         np.sin(theta0)*np.cos(phi0-phi_n))
            AF += np.exp(1j*phase)

    AFn = np.abs(AF) / (np.max(np.abs(AF))+1e-12)
    AFdb = 20*np.log10(AFn+1e-12)
    AFdb[AFdb < -40] = -40

    return AFdb

AF_pred_dB = compute_AF(elements_pred)

# ==========================================================
# PLOTS
# ==========================================================

# Structure plot
plt.figure(figsize=(6,6))
radii = r0 + delta_r*np.arange(max_rings)
for ring in range(max_rings):
    circ = plt.Circle((0,0), radii[ring], fill=False, alpha=0.3)
    plt.gca().add_patch(circ)
    N = elements_pred[ring]
    if N > 0:
        ang = np.linspace(0,2*np.pi, N, endpoint=False)
        plt.scatter(radii[ring]*np.cos(ang), radii[ring]*np.sin(ang),
                    color="red", s=60)
plt.gca().set_aspect("equal")
plt.title("Predicted Antenna Structure")
plt.grid(True)
plt.show()

# Radiation pattern (polar)
plt.figure(figsize=(8,6))
ax = plt.subplot(111, polar=True)
ax.plot(theta, AF_pred_dB)
ax.set_title("Predicted Radiation Pattern (Polar)")
ax.set_rlim([-40,0])
plt.show()

# Cartesian
plt.figure(figsize=(10,5))
plt.plot(theta_deg, AF_pred_dB)
plt.title("Predicted Radiation Pattern")
plt.xlabel("Angle (°)")
plt.ylabel("Gain (dB)")
plt.grid(True)
plt.show()
