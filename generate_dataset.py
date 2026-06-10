import numpy as np
import matplotlib.pyplot as plt
from scipy.signal import find_peaks
import os
import scipy.io

# ============================================================
#                VISUAL START MESSAGE
# ============================================================
def clear_console():
    print("\n" + "="*80 + "\n" + " "*30 + "NEW EXECUTION\n" + "="*80 + "\n")
clear_console()


# ============================================================
#                CONFIGURATION PARAMETERS
# ============================================================
nb_samples = 4000         # dataset size
max_rings = 5             # number of rings in antenna
max_elements = 10         # max elements per ring

theta0_max_deg = 180      # pointing angle range

carrierFreq = 2.45e9      # 2.45 GHz WiFi band
c = 3e8
lambda_ = c / carrierFreq
k = 2 * np.pi / lambda_

# Ring radii
r0 = 0.2 * lambda_
delta_r = 0.5 * lambda_

np.random.seed(46)        # reproducibility


# ============================================================
#                DATA MATRIX ALLOCATION
# ============================================================
# OUTPUT (to predict)
Moutput = np.zeros((max_rings, nb_samples))

# INPUT (features for learning)
# 0: main lobe gain
# 1: side-lobe level
# 2: HPBW
# 3: theta0deg
Minput = np.zeros((4, nb_samples))


# ============================================================
#                MAIN DATA GENERATION LOOP
# ============================================================
theta = np.linspace(0, 2 * np.pi, 1000)
theta_deg = np.rad2deg(theta)

for sample_idx in range(nb_samples):

    # ------------------------------
    # Random architecture
    # ------------------------------
    while True:
        elements_per_ring = np.random.randint(0, max_elements + 1, size=max_rings)
        if np.sum(elements_per_ring > 0) > 0:     # ensure at least 1 ring active
            break

    Moutput[:, sample_idx] = elements_per_ring


    # ------------------------------
    # Random pointing angle
    # ------------------------------
    theta0deg = np.random.uniform(0, theta0_max_deg)
    theta0 = np.deg2rad(theta0deg)
    phi0 = 0


    # ------------------------------
    # Compute AF for this configuration
    # ------------------------------
    radii = r0 + delta_r * np.arange(max_rings)

    AF_az = np.zeros_like(theta, dtype=complex)

    for ring in range(max_rings):
        N = elements_per_ring[ring]
        if N == 0:
            continue
        a = radii[ring]

        phi_n = 2 * np.pi * np.arange(N) / N

        for n in range(N):
            phase = k * a * (np.sin(theta) * np.cos(phi_n[n]) -
                             np.sin(theta0) * np.cos(phi0 - phi_n[n]))
            AF_az += np.exp(1j * phase)

    # Normalized AF
    AF_abs = np.abs(AF_az)
    AF_norm = AF_abs / (np.max(AF_abs) + np.finfo(float).eps)
    AF_dB = 20 * np.log10(AF_norm + np.finfo(float).eps)
    AF_dB[AF_dB < -40] = -40


    # ------------------------------
    # Main Lobe Gain (non normalized)
    # ------------------------------
    maxVal = np.max(AF_abs)
    main_lobe_gain = 20 * np.log10(maxVal + np.finfo(float).eps)


    # ------------------------------
    # HPBW calculation
    # ------------------------------
    maxIdx = np.argmax(AF_dB)
    maxVal_dB = AF_dB[maxIdx]
    halfPower = maxVal_dB - 3

    AF_ext = np.concatenate((AF_dB, AF_dB, AF_dB))
    theta_ext = np.concatenate((theta_deg - 360, theta_deg, theta_deg + 360))

    maxIdx_ext = maxIdx + len(theta_deg)

    leftIdx = np.where(AF_ext[:maxIdx_ext] <= halfPower)[0]
    rightIdx = np.where(AF_ext[maxIdx_ext:] <= halfPower)[0]

    if len(leftIdx) == 0 or len(rightIdx) == 0:
        HPBW = 180
    else:
        left = leftIdx[-1]
        right = maxIdx_ext + rightIdx[0]
        HPBW = theta_ext[right] - theta_ext[left]


    # ------------------------------
    # Side-Lobe Level (SSL)
    # ------------------------------
    peaks, _ = find_peaks(AF_norm, distance=5)

    if len(peaks) <= 1:
        true_SSL = 0
    else:
        pks = AF_norm[peaks]
        sorted_idx = np.argsort(pks)[::-1]
        sorted_pks = pks[sorted_idx]

        # largest = main lobe
        # second largest = first side lobe
        true_SSL = 20 * np.log10(sorted_pks[1] + np.finfo(float).eps)


    # ------------------------------
    # Store in Minput
    # ------------------------------
    Minput[0, sample_idx] = main_lobe_gain
    Minput[1, sample_idx] = true_SSL
    Minput[2, sample_idx] = HPBW
    Minput[3, sample_idx] = theta0deg


# ============================================================
#                SAVE RAW DATA (MAT + NPY)
# ============================================================
script_dir = os.path.dirname(os.path.abspath(__file__))

np.save(os.path.join(script_dir, "Minput.npy"), Minput)
np.save(os.path.join(script_dir, "Moutput.npy"), Moutput)

scipy.io.savemat(os.path.join(script_dir, "Minput.mat"), {"Minput": Minput})
scipy.io.savemat(os.path.join(script_dir, "Moutput.mat"), {"Moutput": Moutput})

print("Saved raw dataset Minput and Moutput")

# ============================================================
#                MAKE BILSTM DATASET (TIME-DEPENDENT)
# ============================================================
seq_len = 30  # sequence length for BiLSTM

# Transpose to (N, features)
Minput_T = Minput.T  # (N, 4)
Moutput_T = Moutput.T  # (N, 5)

# Allocate dataset
X_bilstm = np.zeros((nb_samples, seq_len, 4))

for i in range(nb_samples):
    base = Minput_T[i]  # (4,)

    # Smooth cumulative noise over time -> time dependence
    drift = np.cumsum(np.random.normal(0, 0.01, size=(seq_len, 4)), axis=0)

    # Sequence evolves over time
    X_bilstm[i] = base + drift

# Labels unchanged: shape (N, 5)
Y_bilstm = Moutput_T

# Save BILSTM dataset
np.save(os.path.join(script_dir, "X_bilstm.npy"), X_bilstm)
np.save(os.path.join(script_dir, "Y_bilstm.npy"), Y_bilstm)

print("Time-dependent BiLSTM dataset generated:")
print("X_bilstm:", X_bilstm.shape)
print("Y_bilstm:", Y_bilstm.shape)
