# Phase 1 : Pipeline de données California Housing
# Choix : split PUIS scaler.fit(X_train) pour éviter le data leakage

import numpy as np
from sklearn.datasets import fetch_california_housing
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

housing = fetch_california_housing()
X, y = housing.data, housing.target

X_train_full, X_test, y_train_full, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)
X_train, X_val, y_train, y_val = train_test_split(
    X_train_full, y_train_full, test_size=0.2, random_state=42
)

scaler = StandardScaler()
X_train_norm = scaler.fit_transform(X_train)
X_val_norm = scaler.transform(X_val)
X_test_norm = scaler.transform(X_test)

print(f"X_train shape : {X_train_norm.shape}")
print(f"X_val shape   : {X_val_norm.shape}")
print(f"X_test shape  : {X_test_norm.shape}")

print(f"\nX_train_norm mean (par feature) : {X_train_norm.mean(axis=0).round(6)}")
print(f"X_train_norm std  (par feature) : {X_train_norm.std(axis=0).round(6)}")

print(f"\nFeature names ({len(housing.feature_names)}) : {housing.feature_names}")
assert len(housing.feature_names) == 8

print(f"\nX_test_norm mean (par feature) : {X_test_norm.mean(axis=0).round(4)}")

X_extreme = np.array([[99999, -99999, 0, 0, 0, 0, 37.0, -120.0]])
X_extreme_norm = scaler.transform(X_extreme)
print(f"\nX_extreme normalisé : {X_extreme_norm.round(2)}")
print(f"MedInc normalisé : {X_extreme_norm[0, 0]:.2f}")

# X_train shape : (13209, 8)
# X_val shape   : (3303, 8)
# X_test shape  : (4128, 8)

# X_train_norm mean (par feature) : [-0. -0.  0. -0.  0.  0.  0. -0.]
# X_train_norm std  (par feature) : [1. 1. 1. 1. 1. 1. 1. 1.]

# Feature names (8) : ['MedInc', 'HouseAge', 'AveRooms', 'AveBedrms', 'Population', 'AveOccup', 'Latitude', 'Longitude']

# X_test_norm mean (par feature) : [-0.0204  0.0157 -0.0077  0.006  -0.0047 -0.0093 -0.0282  0.0319]

# X_extreme normalisé : [[ 5.29124e+04 -7.94564e+03 -2.56000e+00 -2.87000e+00 -1.25000e+00
#   -4.40000e-01  6.30000e-01 -2.10000e-01]]
# MedInc normalisé : 52912.40