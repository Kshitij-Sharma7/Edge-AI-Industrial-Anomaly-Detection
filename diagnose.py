import numpy as np
import pandas as pd
import tensorflow as tf

tflite = tf.lite

WINDOW    = 50
scaler_min   = np.load('scaler_min.npy')
scaler_scale = np.load('scaler_scale.npy')
THRESHOLD = float(np.load('threshold.npy'))

def scale(x):
    return (x - scaler_min) / scaler_scale

interpreter = tflite.Interpreter(model_path='autoencoder.tflite')
interpreter.allocate_tensors()
inp = interpreter.get_input_details()[0]
out = interpreter.get_output_details()[0]

def infer(window):
    x = window.reshape(1, WINDOW, 1).astype(np.float32)
    interpreter.set_tensor(inp['index'], x)
    interpreter.invoke()
    recon = interpreter.get_tensor(out['index'])
    return float(np.mean(np.power(x - recon, 2)))

df      = pd.read_csv('test.csv')
values  = scale(df['value'].values)
labels  = df['label'].values

errors, true_labels = [], []

for i in range(0, len(values) - WINDOW, WINDOW):
    window = values[i:i+WINDOW]
    error  = infer(window)
    errors.append(error)
    true_labels.append(int(labels[i]))   # label of first sample in window

errors      = np.array(errors)
true_labels = np.array(true_labels)

normal_errors   = errors[true_labels == 0]
anomaly_errors  = errors[true_labels == 1]

print(f"Current threshold:       {THRESHOLD:.6f}")
print(f"")
print(f"NORMAL windows    ({len(normal_errors):>4}):")
print(f"  min={normal_errors.min():.6f}  mean={normal_errors.mean():.6f}  "
      f"p95={np.percentile(normal_errors,95):.6f}  max={normal_errors.max():.6f}")
print(f"")
print(f"ANOMALY windows   ({len(anomaly_errors):>4}):")
print(f"  min={anomaly_errors.min():.6f}  mean={anomaly_errors.mean():.6f}  "
      f"p95={np.percentile(anomaly_errors,95):.6f}  max={anomaly_errors.max():.6f}")
print(f"")

# Find the threshold that maximises F1
from sklearn.metrics import f1_score, precision_score, recall_score

best_f1, best_thresh = 0, 0
for t in np.linspace(errors.min(), errors.max(), 500):
    preds = (errors > t).astype(int)
    f1 = f1_score(true_labels, preds, zero_division=0)
    if f1 > best_f1:
        best_f1, best_thresh = f1, t

best_preds = (errors > best_thresh).astype(int)
print(f"Best threshold (max F1):  {best_thresh:.6f}")
print(f"  F1={best_f1:.3f}  "
      f"Precision={precision_score(true_labels, best_preds, zero_division=0):.3f}  "
      f"Recall={recall_score(true_labels, best_preds, zero_division=0):.3f}")
print(f"")

# Show what a few candidate thresholds look like
print(f"Threshold sweep:")
print(f"{'Threshold':>12}  {'Precision':>10}  {'Recall':>8}  {'F1':>8}")
print("-" * 46)
for t in np.linspace(errors.min(), errors.max(), 10):
    preds = (errors > t).astype(int)
    p = precision_score(true_labels, preds, zero_division=0)
    r = recall_score(true_labels, preds, zero_division=0)
    f1 = f1_score(true_labels, preds, zero_division=0)
    marker = "  ← current" if abs(t - THRESHOLD) < (errors.max()-errors.min())/20 else ""
    print(f"{t:>12.6f}  {p:>10.3f}  {r:>8.3f}  {f1:>8.3f}{marker}")
