# ==========================================================
# BILSTM EVALUATION WITH ITERATIVE REFINEMENT
# ==========================================================

import numpy as np
import torch
import torch.nn as nn
import matplotlib.pyplot as plt
from scipy.signal import find_peaks
import os
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))

# ==========================================================
# 1) DEVICE
# ==========================================================
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
print("Testing on:", DEVICE)

# ==========================================================
# 2) MODEL (matches training EXACTLY)
# ==========================================================
class BiLSTMModel(nn.Module):
    def __init__(self, input_dim=3, hidden_dim=128, num_layers=2, output_dim=4):
        super().__init__()

        # ---- match training: core input + feedback channels ----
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
# 3) LOAD DATA
# ==========================================================
X_test  = np.load(os.path.join(SCRIPT_DIR, "X_test.npy"))
Y_test  = np.load(os.path.join(SCRIPT_DIR, "Y_test.npy"))

print("X_test shape:", X_test.shape)
print("Y_test shape:", Y_test.shape)

# === RANDOM SAMPLE EACH RUN ===
sample_idx = np.random.randint(0, len(X_test))
print(f"\nRandom test sample selected: {sample_idx}")

architecture_reference = Y_test[sample_idx]  # numpy array shape (output_dim,)


# ==========================================================
# 4) RESTORE MODEL
# ==========================================================
model = BiLSTMModel(
    input_dim=X_test.shape[2],
    hidden_dim=128,
    num_layers=2,
    output_dim=Y_test.shape[1]
).to(DEVICE)

model.load_state_dict(
    torch.load(os.path.join(SCRIPT_DIR, "bilstm_model.pth"), map_location=DEVICE)
)


# ==========================================================
# 5) AUTOREGRESSIVE / REFINEMENT PREDICTION (K steps)
#    NOTE: uses ground-truth Y to compute error_feedback
# ==========================================================
K = 5  # matches training

def autoreg_refine_steps(model, x_batch, y_ref, K):
    """
    x_batch: tensor shape (1, seq_len, core_input_dim)
    y_ref: numpy array shape (output_dim,) -- used to compute feedback (matches training)
    returns: numpy array shape (K, output_dim)
    """
    seq_len = x_batch.shape[1]
    device = x_batch.device

    # start with zero feedback
    error_feedback = torch.zeros((1, model.feedback_dim), device=device)

    preds = []

    with torch.no_grad():
        for step in range(K):
            # replicate error across seq length
            error_rep = error_feedback.unsqueeze(1).repeat(1, seq_len, 1)   # (1, seq_len, feedback_dim)

            # concat original core inputs with feedback channels
            X_input = torch.cat([x_batch, error_rep], dim=2)  # (1, seq_len, input_dim+feedback_dim)

            y = model(X_input)  # (1, output_dim)
            preds.append(y.detach().cpu().numpy().flatten())

            # compute new error (using ground-truth, to follow training behaviour)
            # y_ref is numpy; convert to tensor on device
            y_ref_t = torch.tensor(y_ref, dtype=torch.float32, device=device).unsqueeze(0)  # (1, output_dim)
            error_feedback = (y_ref_t - y)  # (1, output_dim)

    return np.array(preds)  # (K, output_dim)


# prepare sample
x = torch.tensor(X_test[sample_idx:sample_idx+1], dtype=torch.float32).to(DEVICE)  # (1, seq_len, core_input_dim)
y_steps = autoreg_refine_steps(model, x, architecture_reference, K)  # (K, output_dim)

# final-step prediction (used for antenna structure + metrics)
architecture_predicted_final = y_steps[-1].copy()


# ==========================================================
# 6) RADIATION PATTERN CONSTANTS (same as dataset)
# ==========================================================
lambda0 = 1
k = 2 * np.pi / lambda0

theta0deg = 0
phi0deg = 0
theta0 = np.deg2rad(theta0deg)
phi0 = np.deg2rad(phi0deg)

theta = np.linspace(0, 2 * np.pi, 720)
phi = np.zeros_like(theta)
theta_deg = np.rad2deg(theta)

# Ring geometry
max_rings = 5
r0 = 0.5
delta_r = 0.5


# ==========================================================
# 7) DECODE OUTPUT INTO ELEMENTS-PER-RING
# ==========================================================
def decode_architecture(V):
    V = np.maximum(V, 0)
    return np.round(V).astype(int)

elements_ref = decode_architecture(architecture_reference)
elements_pred_final = decode_architecture(architecture_predicted_final)

# decode for every step to plot evolution
elements_steps = np.array([decode_architecture(v) for v in y_steps])

print("\nReference rings:", elements_ref)
print("Final-step predicted rings:", elements_pred_final)


# ==========================================================
# 8) PERFORMANCE AND RADIATION COMPUTATION
# ==========================================================
def calcul_AF_performance_metrics(elements_per_ring):
    rings = len(elements_per_ring)
    radii = r0 + delta_r * np.arange(max_rings)

    AF_az = np.zeros_like(theta, dtype=complex)

    for ring in range(rings):
        a = radii[ring]
        N = elements_per_ring[ring]
        if N == 0:
            continue

        phi_n = 2 * np.pi * np.arange(N) / N

        for n in range(N):
            phase = k * a * (np.sin(theta) * np.cos(phi - phi_n[n]) -
                             np.sin(theta0) * np.cos(phi0 - phi_n[n]))
            AF_az += np.exp(1j * phase)

    AF_norm_az = np.abs(AF_az) / (np.max(np.abs(AF_az)) + 1e-12)
    AF_dB_az = 20 * np.log10(AF_norm_az + 1e-12)
    AF_dB_az[AF_dB_az < -40] = -40

    AF_abs_az = np.abs(AF_az)
    maxVal = np.max(AF_abs_az)
    maxVal_non_norm = 20 * np.log10(maxVal + 1e-12)

    maxVal_dB = np.max(AF_dB_az)
    maxIdx = np.argmax(AF_dB_az)
    halfPower = maxVal_dB - 3

    AF_dB_ext = np.concatenate((AF_dB_az, AF_dB_az, AF_dB_az))
    theta_deg_ext = np.concatenate((theta_deg - 360, theta_deg, theta_deg + 360))
    maxIdx_ext = maxIdx + len(theta_deg)

    leftIdx_ext = np.where(AF_dB_ext[:maxIdx_ext] <= halfPower)[0]
    leftIdx_ext = leftIdx_ext[-1] if len(leftIdx_ext) > 0 else None

    rightIdx_ext = np.where(AF_dB_ext[maxIdx_ext:] <= halfPower)[0]
    rightIdx_ext = rightIdx_ext[0] + maxIdx_ext if len(rightIdx_ext) > 0 else None

    if leftIdx_ext is None or rightIdx_ext is None:
        HPBW = 180
    else:
        HPBW = theta_deg_ext[rightIdx_ext] - theta_deg_ext[leftIdx_ext]

    responseLin = AF_norm_az
    peaks, _ = find_peaks(responseLin, distance=5)
    pk = responseLin[peaks]

    if len(pk) == 0:
        main_lobe_gain = maxVal_non_norm
        true_SSL_gain = 0
    else:
        sorted_idx = np.argsort(pk)[::-1]
        sorted_pk = pk[sorted_idx]

        threshold_dB = 1
        main_lobes_idx = np.where(
            20*np.log10(sorted_pk + 1e-12) >=
            20*np.log10(sorted_pk[0] + 1e-12) - threshold_dB
        )[0]

        side_lobe_idx = np.setdiff1d(np.arange(len(sorted_pk)), main_lobes_idx)

        main_lobe_gain = maxVal_non_norm
        true_SSL_gain = (
            20*np.log10(sorted_pk[side_lobe_idx[0]] + 1e-12)
            if len(side_lobe_idx) > 0
            else 0
        )

    return AF_dB_az, HPBW, main_lobe_gain, true_SSL_gain


# Compute patterns for reference and final prediction
AF_ref_dB, HPBW_ref, gain_main_ref, SSL_ref = calcul_AF_performance_metrics(elements_ref)
AF_pred_final_dB, HPBW_pred, gain_main_pred, SSL_pred = calcul_AF_performance_metrics(elements_pred_final)

# Compute patterns for all steps (for plotting)
AF_steps = [calcul_AF_performance_metrics(elements_steps[i])[0] for i in range(K)]


# ==========================================================
# 9) ANTENNA STRUCTURE PLOT (FROM FINAL STEP ONLY)
# ==========================================================
def plot_antenna_structure(ref, pred):
    radii = r0 + delta_r * np.arange(max_rings)

    fig, ax = plt.subplots(figsize=(7, 7))

    for ring in range(max_rings):
        r = radii[ring]
        circ = plt.Circle((0, 0), r, color="gray", fill=False, linestyle="--", alpha=0.3)
        ax.add_patch(circ)

        # Real elements = filled dots
        N_ref = ref[ring]
        if N_ref > 0:
            ang = np.linspace(0, 2*np.pi, N_ref, endpoint=False)
            ax.scatter(r*np.cos(ang), r*np.sin(ang),
                       color="blue", s=50, label="Réel" if ring == 0 else "",
                       marker="o")

        # Predicted elements = X markers (from final step)
        N_pred = pred[ring]
        if N_pred > 0:
            ang2 = np.linspace(0, 2*np.pi, N_pred, endpoint=False)
            ax.scatter(r*np.cos(ang2), r*np.sin(ang2),
                       color="red", s=70, label="Prédit (final)" if ring == 0 else "",
                       marker="x")

    ax.set_aspect("equal")
    ax.set_title("Structure de l’antenne : Réel vs Prédit (final step)")
    ax.set_xlabel("x (m)")
    ax.set_ylabel("y (m)")
    ax.grid(True)
    ax.legend()
    plt.show()

plot_antenna_structure(elements_ref, elements_pred_final)


# ==========================================================
# 10) RADIATION PLOTS — show all K steps + reference
# ==========================================================
# POLAR: reference + steps
plt.figure(figsize=(9, 7))
ax = plt.subplot(111, polar=True)
ax.plot(theta, AF_ref_dB, label="Référence", linewidth=2, color="black")

cmap = plt.cm.viridis(np.linspace(0.2, 1.0, K))
for i in range(K):
    ax.plot(theta, AF_steps[i],linewidth=1, linestyle="--", label=f"Step {i+1}", color=cmap[i])

ax.set_title("Diagramme de rayonnement — Steps 1..K (polar)")
ax.set_rlim([-40, 0])
ax.legend(loc="upper right")
plt.show()

# CARTESIAN: reference + steps
plt.figure(figsize=(11, 6))
plt.plot(theta_deg, AF_ref_dB, label="Référence", linewidth=2, color="black")
for i in range(K):
    plt.plot(theta_deg, AF_steps[i],linewidth=1, linestyle="--", label=f"Step {i+1}")
plt.xlabel("Azimut (°)")
plt.ylabel("Gain (dB)")
plt.title("Diagramme de rayonnement — Steps 1..K (cartesian)")
plt.grid(True)
plt.legend()
plt.tight_layout()
plt.show()


# ==========================================================
# 11) METRICS + ERRORS (use final-step prediction)
# ==========================================================
print(f"\ntheta0deg : {theta0deg:.2f}°")

print("\n--- Performances Référence ---")
print(f"Gain lobe principal : {gain_main_ref:.2f} dB")
print(f"True Side Lobe Gain : {SSL_ref:.2f} dB")
print(f"HPBW                : {HPBW_ref:.2f}°")

print("\n--- Performances Prédiction (final step) ---")
print(f"Gain lobe principal : {gain_main_pred:.2f} dB")
print(f"True Side Lobe Gain : {SSL_pred:.2f} dB")
print(f"HPBW                : {HPBW_pred:.2f}°")

# MAE (final-step)
mae_gain = abs(gain_main_pred - gain_main_ref)
mae_ssl = abs(SSL_pred - SSL_ref)
mae_hpbw = abs(HPBW_pred - HPBW_ref)

print("\n=== MAE (final step) ===")
print(f"MAE Gain lobe principal : {mae_gain:.2f} dB")
print(f"MAE True SSL Gain       : {mae_ssl:.2f} dB")
print(f"MAE HPBW                : {mae_hpbw:.2f}°")

# Relative errors (final-step)
max_main = np.max(np.abs(Y_test[:, 0]))
max_ssl  = np.max(np.abs(Y_test[:, 1]))
max_hpbw = np.max(np.abs(Y_test[:, 2]))

w1 = w2 = w3 = 0.33

err_rel_gain = mae_gain / (abs(max_main) + 1e-8)
err_rel_ssl  = mae_ssl  / (abs(max_ssl) + 1e-8)
err_rel_hpbw = mae_hpbw / 180

error_global = (
    w1 * err_rel_gain * 100 +
    w2 * err_rel_ssl  * 100 +
    w3 * err_rel_hpbw * 100
)

print("\n=== Erreurs relatives (%) (final step) ===")
print(f"Erreur relative Gain lobe principal : {err_rel_gain*100:.2f} %")
print(f"Erreur relative True SSL Gain       : {err_rel_ssl*100:.2f} %")
print(f"Erreur relative HPBW                : {err_rel_hpbw*100:.2f} %")

print(f"\nErreur globale pondérée : {error_global:.2f} %")
