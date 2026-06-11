import numpy as np
import pandas as pd
import tflite_runtime.interpreter as tflite
import time

WINDOW = 50
THRESHOLD = float(np.load('threshold.npy'))
scaler_min   = np.load('scaler_min.npy')
scaler_scale = np.load('scaler_scale.npy')

def scale(x):
    return (x - scaler_min) * scaler_scale

# Load TFLite model
interpreter = tflite.Interpreter(model_path='autoencoder.tflite')
interpreter.allocate_tensors()
inp = interpreter.get_input_details()[0]
out = interpreter.get_output_details()[0]

def infer(window):
    """Run one inference. window shape: (WINDOW,)"""
    x = window.reshape(1, WINDOW, 1).astype(np.float32)
    interpreter.set_tensor(inp['index'], x)
    interpreter.invoke()
    recon = interpreter.get_tensor(out['index'])
    return float(np.mean(np.power(x - recon, 2)))

# Load test data
df = pd.read_csv('test.csv')
values = scale(df['value'].values)
labels = df['label'].values if 'label' in df.columns else None

print(f"\nThreshold: {THRESHOLD:.6f}")
print(f"{'Sample':>8}  {'Recon Error':>12}  {'Status':<12}  {'True Label'}")
print("-" * 55)

tp = fp = tn = fn = 0

for i in range(0, len(values) - WINDOW, WINDOW):   # non-overlapping windows for speed
    window = values[i:i+WINDOW]
    t0     = time.perf_counter()
    error  = infer(window)
    ms     = (time.perf_counter() - t0) * 1000

    is_anomaly = error > THRESHOLD
    true_label = int(labels[i]) if labels is not None else '?'

    status = "ANOMALY  ⚠" if is_anomaly else "normal"

    if labels is not None:
        if is_anomaly and true_label == 1:   tp += 1
        elif is_anomaly and true_label == 0: fp += 1
        elif not is_anomaly and true_label == 0: tn += 1
        else: fn += 1

    print(f"{i:>8}  {error:>12.6f}  {status:<14}  {true_label}   ({ms:.1f} ms)")
    time.sleep(0.05)   # simulate streaming; remove for max speed

if labels is not None and (tp+fp+tn+fn) > 0:
    precision = tp/(tp+fp) if (tp+fp) > 0 else 0
    recall    = tp/(tp+fn) if (tp+fn) > 0 else 0
    print(f"\n--- Results ---")
    print(f"Precision: {precision:.2f}  |  Recall: {recall:.2f}")
    print(f"TP={tp}  FP={fp}  TN={tn}  FN={fn}")
