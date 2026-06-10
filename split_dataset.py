import numpy as np
from sklearn.model_selection import train_test_split
import os

# ============================================================
#              LOAD GENERATED BILSTM DATASET
# ============================================================
script_dir = os.path.dirname(os.path.abspath(__file__))

X = np.load(os.path.join(script_dir, "X_bilstm.npy"))   # shape (N, seq_len, 4)
Y = np.load(os.path.join(script_dir, "Y_bilstm.npy"))   # shape (N, 5)

print("Loaded dataset:")
print("X:", X.shape)
print("Y:", Y.shape)


# ============================================================
#              TRAIN / TEST SPLIT
# ============================================================
test_ratio = 0.2     # 20% test set
shuffle_data = True   # Always recommended
random_seed = 42      # for reproducibility

X_train, X_test, Y_train, Y_test = train_test_split(
    X, Y,
    test_size=test_ratio,
    shuffle=shuffle_data,
    random_state=random_seed
)

print("\nDataset split:")
print("X_train:", X_train.shape)
print("Y_train:", Y_train.shape)
print("X_test :", X_test.shape)
print("Y_test :", Y_test.shape)


# ============================================================
#              SAVE SPLIT DATASETS
# ============================================================
np.save(os.path.join(script_dir, "X_train.npy"), X_train)
np.save(os.path.join(script_dir, "Y_train.npy"), Y_train)
np.save(os.path.join(script_dir, "X_test.npy"), X_test)
np.save(os.path.join(script_dir, "Y_test.npy"), Y_test)

print("\nTraining and testing datasets saved successfully.")
print("Files created:")
print("- X_train.npy")
print("- Y_train.npy")
print("- X_test.npy")
print("- Y_test.npy")

