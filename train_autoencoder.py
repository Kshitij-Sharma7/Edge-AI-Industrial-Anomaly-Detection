import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler
import tensorflow as tf

WINDOW = 50   # samples per sequence fed into the model
STEP   = 1    # stride between windows

def make_windows(series, window, step):
    return np.array([series[i:i+window] for i in range(0, len(series)-window, step)])

# --- Load & scale ---
train_raw = pd.read_csv('train.csv')['value'].values
scaler = MinMaxScaler()
train_scaled = scaler.fit_transform(train_raw.reshape(-1,1)).flatten()

X_train = make_windows(train_scaled, WINDOW, STEP)
X_train = X_train.reshape(-1, WINDOW, 1)   # (samples, timesteps, features)

# --- Build autoencoder ---
inputs = tf.keras.Input(shape=(WINDOW, 1))
# Encoder
x = tf.keras.layers.Conv1D(16, 3, activation='relu', padding='same')(inputs)
x = tf.keras.layers.MaxPooling1D(2, padding='same')(x)
x = tf.keras.layers.Conv1D(8, 3, activation='relu', padding='same')(x)
encoded = tf.keras.layers.MaxPooling1D(2, padding='same')(x)
# Decoder
x = tf.keras.layers.Conv1D(8, 3, activation='relu', padding='same')(encoded)
x = tf.keras.layers.UpSampling1D(2)(x)
x = tf.keras.layers.Conv1D(16, 3, activation='relu', padding='same')(x)
x = tf.keras.layers.UpSampling1D(2)(x)
# Trim back to original length if needed (UpSampling can overshoot)
x = tf.keras.layers.Lambda(lambda t: t[:, :WINDOW, :])(x)
decoded = tf.keras.layers.Conv1D(1, 3, activation='sigmoid', padding='same')(x)

autoencoder = tf.keras.Model(inputs, decoded)
autoencoder.compile(optimizer='adam', loss='mse')
autoencoder.summary()

# --- Train ---
history = autoencoder.fit(
    X_train, X_train,
    epochs=30,
    batch_size=32,
    validation_split=0.1,
    shuffle=True
)

# --- Set anomaly threshold (95th percentile of train reconstruction error) ---
recon = autoencoder.predict(X_train)
mse   = np.mean(np.power(X_train - recon, 2), axis=(1, 2))
threshold = float(np.percentile(mse, 95))
print(f"\nAnomaly threshold (95th pct): {threshold:.6f}")

# Save threshold for inference later
np.save('threshold.npy', threshold)
np.save('scaler_min.npy', scaler.data_min_)
np.save('scaler_scale.npy', scaler.scale_)

# --- Export to TFLite ---
converter = tf.lite.TFLiteConverter.from_keras_model(autoencoder)
# Optional: enable quantization to shrink the model (great for STM32 later)
# converter.optimizations = [tf.lite.Optimize.DEFAULT]
tflite_model = converter.convert()

with open('autoencoder.tflite', 'wb') as f:
    f.write(tflite_model)

size_kb = len(tflite_model) / 1024
print(f"Saved autoencoder.tflite  ({size_kb:.1f} KB)")
