# Edge AI Industrial Anomaly Detection

An end-to-end Machine Learning pipeline designed to run directly on edge devices (like the STM32) for real-time industrial anomaly detection. This project uses a 1-Dimensional Convolutional Autoencoder to monitor continuous streaming sensor data (e.g., valve volume flow rate) and instantly detect faults, all without requiring an internet connection or cloud compute.

## 🧠 The Theory & Architecture

### Why Edge AI?
In industrial IoT environments, machines generate massive amounts of continuous sensor data. Sending all this data to the cloud introduces latency, consumes expensive bandwidth, and poses security risks. This project pushes the intelligence to the "Edge", analyzing the data exactly where it is generated.

### The Autoencoder Approach (Unsupervised Learning)
In the real world, "normal" machine data is abundant, but anomalous data (actual faults) is rare and hard to label. Therefore, this model uses **Unsupervised Learning**:
1.  **Training:** The 1D Convolutional Autoencoder is trained *only* on normal, healthy sensor data. Its hourglass-like architecture forces the model to compress the data through a narrow bottleneck, learning the core patterns of "normal" machinery behavior, and then reconstruct it.
2.  **Detection:** During real-time inference, the model attempts to reconstruct the incoming data. If the machine is operating normally, the reconstruction error (Mean Squared Error) is very low. If an anomaly occurs, the model fails to reconstruct the unfamiliar pattern, causing the MSE to spike. If the MSE crosses a calculated threshold (the 95th percentile of training error), an anomaly is flagged.

### Why TFLite and 1D CNNs?
*   **TensorFlow Lite (TFLite):** Standard TensorFlow is memory-heavy and includes training ops. TFLite strips away training operations, leaving a highly optimized, lightweight runtime perfect for constrained devices. It leverages the XNNPACK delegate to drastically speed up math on ARM CPUs.
*   **1D CNNs:** Instead of heavy sequential models like LSTMs, 1D Convolutional Neural Networks efficiently extract temporal features in parallel. They require significantly fewer parameters, enabling sub-millisecond inference speeds.

---

## 📈 Results & Performance

This model was trained on the SKAB (Skoltech Anomaly Benchmark) dataset, focusing on `Volume Flow RateRMS`.

| Metric | Result | Notes |
| :--- | :--- | :--- |
| **Precision** | **0.89 (89%)** | Highly accurate alerts; very low false positive rate. |
| **Recall** | **0.69 (69%)** | Successfully catches the majority of critical faults. |
| **Inference Latency** | **~0.4 ms** | Sub-millisecond latency per window on a Raspberry Pi CPU. |
| **Model Size** | **15.9 KB** | Extremely lightweight footprint, suitable for microcontrollers. |

---

## 🛠️ Setup & Installation

The following instructions are tailored for a Debian-based Linux environment, such as Raspberry Pi OS.

### 1. System Dependencies
Update your system and install Python virtual environment tools:
```bash
sudo apt update && sudo apt upgrade -y
sudo apt install -y python3-pip python3-venv git
```

### 2. Clone & Setup Workspace
Create a directory for the project and initialize a virtual environment:
```bash
mkdir ~/anomaly-detection && cd ~/anomaly-detection
python3 -m venv venv
source venv/bin/activate
```

### 3. Install Python Packages
Install the required data science libraries and TensorFlow tools:
```bash
pip install numpy pandas scikit-learn matplotlib
pip install tflite-runtime
pip install tensorflow
```

---

## 🚀 How to Run

Make sure your virtual environment is activated (`source venv/bin/activate`) before running the scripts.

### Step 1: Generate Dataset Splits
Process the raw CSV dataset to extract the targeted sensor data, and split it into a pure-normal `train.csv` and an anomaly-inclusive `test.csv`.
```bash
python generate_data.py
```

### Step 2: Train the Autoencoder
Train the neural network, calculate the threshold, and export the optimized model. This will output a lightweight `autoencoder.tflite` file.
```bash
python train_autoencoder.py
```

### Step 3: Run Real-Time Detection
Run the TFLite inference engine over the test set. The script will calculate the reconstruction error for each sliding window and flag anomalies in real-time.
```bash
python detect.py
```
