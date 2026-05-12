# Phase 4 : Baseline Pima Diabetes (classification binaire)
# Distribution : ~65% classe 0, ~35% classe 1
# Un modèle qui prédit toujours 0 atteint 65% → c'est notre plancher

import pandas as pd
import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

pima_url = "https://raw.githubusercontent.com/jbrownlee/Datasets/master/pima-indians-diabetes.data.csv"
cols = ['Pregnancies', 'Glucose', 'BloodPressure', 'SkinThickness',
        'Insulin', 'BMI', 'DiabetesPedigreeFunction', 'Age', 'Outcome']
df = pd.read_csv(pima_url, names=cols)

print("Distribution classes :")
print(df['Outcome'].value_counts())
print(f"\nBaseline naïf (toujours 0) : {1 - df['Outcome'].mean():.1%}")

print("\nColonnes avec des zéros suspects :")
print((df == 0).sum())

X = df.drop('Outcome', axis=1).values
y = df['Outcome'].values

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

scaler = StandardScaler()
X_train_norm = scaler.fit_transform(X_train)
X_test_norm = scaler.transform(X_test)

model = keras.Sequential([
    layers.Dense(64, activation='relu', input_shape=(8,)),
    layers.Dense(32, activation='relu'),
    layers.Dense(1, activation='sigmoid')
])
model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])

history = model.fit(X_train_norm, y_train, epochs=100, validation_split=0.2, batch_size=32, verbose=1)

print(f"\nMax val_accuracy : {max(history.history['val_accuracy']):.4f}")
print(f"Moyenne prédictions val : {model.predict(X_test_norm, verbose=0).mean():.4f}")

# Max val_accuracy : 0.7805
# Moyenne prédictions val : 0.3898
