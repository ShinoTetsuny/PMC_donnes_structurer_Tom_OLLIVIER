# Phase 3 : Diagnostic TensorBoard sur California Housing

import datetime
import matplotlib.pyplot as plt
from sklearn.datasets import fetch_california_housing
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from tensorflow import keras
from tensorflow.keras import layers

housing = fetch_california_housing()
X, y = housing.data, housing.target

X_train_full, X_test, y_train_full, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
X_train, X_val, y_train, y_val = train_test_split(X_train_full, y_train_full, test_size=0.2, random_state=42)

scaler = StandardScaler()
X_train_norm = scaler.fit_transform(X_train)
X_val_norm = scaler.transform(X_val)
X_test_norm = scaler.transform(X_test)

def build_regression_model(input_dim):
    model = keras.Sequential([
        layers.Dense(64, activation='relu', input_shape=(input_dim,)),
        layers.Dense(32, activation='relu'),
        layers.Dense(1)
    ])
    model.compile(optimizer='adam', loss='mse', metrics=['mae'])
    return model

def train_with_tensorboard(X_train, y_train, X_val, y_val, run_name, epochs=100):
    log_dir = f"logs/fit/{run_name}_" + datetime.datetime.now().strftime("%H%M%S")
    tb_callback = keras.callbacks.TensorBoard(log_dir=log_dir, histogram_freq=1)
    model = build_regression_model(input_dim=X_train.shape[1])
    history = model.fit(
        X_train, y_train,
        validation_data=(X_val, y_val),
        epochs=epochs, batch_size=32,
        callbacks=[tb_callback], verbose=0
    )
    print(f"Run '{run_name}' terminé. Logs dans {log_dir}")
    return model, history

model_norm, history_norm = train_with_tensorboard(
    X_train_norm, y_train, X_val_norm, y_val, run_name="california_norm"
)
model_raw, history_raw = train_with_tensorboard(
    X_train, y_train, X_val, y_val, run_name="california_raw"
)

test_loss_norm, test_mae_norm = model_norm.evaluate(X_test_norm, y_test, verbose=0)
test_loss_raw, test_mae_raw = model_raw.evaluate(X_test, y_test, verbose=0)

print(f"\nAvec normalisation : MAE = {test_mae_norm:.4f}, MSE = {test_loss_norm:.4f}")
print(f"Sans normalisation : MAE = {test_mae_raw:.4f}, MSE = {test_loss_raw:.4f}")

fig, axes = plt.subplots(1, 2, figsize=(14, 5))
axes[0].plot(history_norm.history['loss'], label='train (norm)', color='blue')
axes[0].plot(history_norm.history['val_loss'], label='val (norm)', color='blue', linestyle='--')
axes[0].plot(history_raw.history['loss'], label='train (raw)', color='red')
axes[0].plot(history_raw.history['val_loss'], label='val (raw)', color='red', linestyle='--')
axes[0].set_title('Loss (MSE)')
axes[0].set_yscale('log')
axes[0].legend()
axes[1].plot(history_norm.history['mae'], label='train (norm)', color='blue')
axes[1].plot(history_norm.history['val_mae'], label='val (norm)', color='blue', linestyle='--')
axes[1].plot(history_raw.history['mae'], label='train (raw)', color='red')
axes[1].plot(history_raw.history['val_mae'], label='val (raw)', color='red', linestyle='--')
axes[1].set_title('MAE')
axes[1].legend()
plt.tight_layout()
plt.show()

# Décommenter sur Colab :
# %load_ext tensorboard
# %tensorboard --logdir logs/fit
