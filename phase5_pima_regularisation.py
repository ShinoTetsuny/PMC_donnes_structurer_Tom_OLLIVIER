# Phase 5 : Régularisation et tuning sur Pima
# Objectif : val_accuracy > baseline Phase 4, recall classe 1 +5pts
# Leviers dans l'ordre : L2 → Early Stopping → Dropout
# Pourquoi cet ordre : L2+ES couvre 80% des cas, Dropout en complément si insuffisant

import pandas as pd
import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, regularizers
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import matplotlib.pyplot as plt

# Preprocessing (reprise Phase 4)
pima_url = "https://raw.githubusercontent.com/jbrownlee/Datasets/master/pima-indians-diabetes.data.csv"
cols = ['Pregnancies', 'Glucose', 'BloodPressure', 'SkinThickness',
        'Insulin', 'BMI', 'DiabetesPedigreeFunction', 'Age', 'Outcome']
df = pd.read_csv(pima_url, names=cols)
X = df.drop('Outcome', axis=1).values
y = df['Outcome'].values

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
scaler = StandardScaler()
X_train_norm = scaler.fit_transform(X_train)
X_test_norm = scaler.transform(X_test)

def build_pima_regularized(l2_lambda=0.01, use_dropout=False):
    model = keras.Sequential()
    model.add(layers.Dense(64, activation='relu', input_shape=(8,),
                           kernel_regularizer=regularizers.l2(l2_lambda)))
    if use_dropout:
        model.add(layers.Dropout(0.3))
    model.add(layers.Dense(32, activation='relu',
                           kernel_regularizer=regularizers.l2(l2_lambda)))
    if use_dropout:
        model.add(layers.Dropout(0.3))
    model.add(layers.Dense(1, activation='sigmoid'))
    model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])
    return model

early_stopping = keras.callbacks.EarlyStopping(
    monitor='val_loss', patience=15, restore_best_weights=True
)

# Config 1 : baseline non régularisé
model_baseline = build_pima_regularized(l2_lambda=0.0, use_dropout=False)
history_baseline = model_baseline.fit(X_train_norm, y_train, epochs=300,
                                       validation_split=0.2, callbacks=[early_stopping], verbose=0)
print(f"Baseline : epochs={len(history_baseline.history['val_loss'])}, "
      f"max val_acc={max(history_baseline.history['val_accuracy']):.4f}")

# Config 2 : L2 seul
early_stopping2 = keras.callbacks.EarlyStopping(monitor='val_loss', patience=15, restore_best_weights=True)
model_l2 = build_pima_regularized(l2_lambda=0.01, use_dropout=False)
history_l2 = model_l2.fit(X_train_norm, y_train, epochs=300,
                           validation_split=0.2, callbacks=[early_stopping2], verbose=0)
print(f"L2 seul  : epochs={len(history_l2.history['val_loss'])}, "
      f"max val_acc={max(history_l2.history['val_accuracy']):.4f}")

# Config 3 : L2 + Dropout
early_stopping3 = keras.callbacks.EarlyStopping(monitor='val_loss', patience=15, restore_best_weights=True)
model_l2_drop = build_pima_regularized(l2_lambda=0.01, use_dropout=True)
history_l2_drop = model_l2_drop.fit(X_train_norm, y_train, epochs=300,
                                     validation_split=0.2, callbacks=[early_stopping3], verbose=0)
print(f"L2+Drop  : epochs={len(history_l2_drop.history['val_loss'])}, "
      f"max val_acc={max(history_l2_drop.history['val_accuracy']):.4f}")

# Courbes val_loss comparatives
fig, axes = plt.subplots(1, 3, figsize=(15, 4))
for ax, hist, title in zip(axes,
    [history_baseline, history_l2, history_l2_drop],
    ['Baseline', 'L2 seul', 'L2 + Dropout']):
    ax.plot(hist.history['loss'], label='train')
    ax.plot(hist.history['val_loss'], label='val')
    ax.axvline(x=len(hist.history['val_loss'])-1, color='r', linestyle='--', alpha=0.5)
    ax.set_title(title)
    ax.legend()
plt.tight_layout()
plt.savefig('phase5_pima_3configs.png')
plt.show()

# Baseline : epochs=28, max val_acc=0.7886
# L2 seul  : epochs=123, max val_acc=0.7724
# L2+Drop  : epochs=114, max val_acc=0.7724