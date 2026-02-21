# HDC Credit Card Fraud Detection System

## Overview
This project is an advanced, real-time **Credit Card Fraud Detection System** built using **Hyperdimensional Computing (HDC)**. Traditionally, fraud detection relies on Heavy Machine Learning algorithms (like Neural Networks or Random Forests). This project instead utilizes HDC, an emerging brain-inspired computing paradigm that represents data points as large, pseudo-random "hypervectors" (e.g., arrays of 10,000 bits). HDC allows for fast training, highly parallelizable operations, and efficient memory usage while maintaining competitive accuracy.

## Project Architecture

The project is broadly split into the core algorithmic backend and two distinct user interfaces (a web dashboard and a desktop application).

### 1. Core Engine: `fraud_detection.py`
This file houses the mathematical and logical operations for the HDC model. 
- **`HDC` Class**: A foundational class handling low-level hyperdimensional operations.
  - **Generation**: Creates dense random hypervectors (vectors of 0s and 1s) with a dimensionality of `D=10,000`.
  - **Binding (XOR)**: Associates two hypervectors together using the bitwise XOR operation.
  - **Bundling (Majority Rule)**: Combines multiple hypervectors into a single vector using element-wise addition and a majority threshold, creating a "Profile" vector.
  - **Similarity**: Computes the Hamming Similarity to measure how closely a test transaction matches a reference profile.

- **`FraudDetectionSystem` Class**: The wrapper system integrating the HDC class with the transaction dataset.
  - **Data Preprocessing & Quantization**: Continuous transaction features (like `V1`-`V28` and `Amount`) are parsed into distinct bins.
  - **Training**: It trains practically on *Normal* data. It binds the feature's predefined hypervector with the specific bin's hypervector that the transaction falls into. The vectors for all features are bundled to represent a transaction, and all training transactions are bundled to form a singular `normal_profile` hypervector.
  - **Prediction**: It converts a new transaction to a hypervector using the same mapping, then calculates the similarity score against the `normal_profile`.

### 2. Web Interface: `app.py` (Streamlit)
A modern, browser-based dashboard utilizing Streamlit.
- **Resource Caching**: Optimizes memory footprint heavily by streaming only necessary rows from the massive `creditcard.csv` iteratively.
- **Manual Inspection Tab**: Allows users to load random simulated transactions (Normal or Fraud) from the dataset, optionally tweak the amount, and manually analyze it to view the HDC similarity score out of 1.0.
- **Live Stream Dashboard**: Simulates a live data pipe. Random transactions are fed through the system continuously. KPIs indicate total streamed data vs. frauds caught, paired with a live visual line chart updating transaction similarity scores against the dynamic threshold.

### 3. Desktop Application: `fraud_app.py` (Tkinter)
A lightweight desktop graphical user interface offering standalone testing.
- Operates primarily on background threading so the GUI doesn't freeze while the model loads or trains.
- Features a "Transaction Input" form to simulate specific scenarios and an "Analysis Result" block visually representing the Confidence/Similarity Score using progress bars.

## How the Algorithm Works (Step-by-Step flow)
1. **Initialization**: The HDC system assigns a unique, purely random 10,000-bit hypervector to every *feature* (column) in the dataset and every possible *bin* (quantized range of values).
2. **Encoding a Transaction**: 
   - A single transaction comes in. For each feature, we identify which bin its value belongs to.
   - We take the hypervector for that *feature* and XOR (bind) it with the hypervector for that *bin*.
   - We do this for all ~30 features, and bundle (sum + majority threshold) them together. We now have one 10,000-bit vector representing the entire transaction.
3. **Training the Normal Profile**:
   - The system encodes a set of ~5000 known Normal transactions. It bundles all 5000 transaction vectors together into one massive master vector, the `normal_profile`.
4. **Scoring a New Transaction**:
   - A new transaction is encoded into its 10,000-bit vector.
   - The system calculates the *Hamming Similarity* (percentage of matching bits) between this new vector and the `normal_profile`.
   - If the similarity is above the derived threshold, it is mostly similar to previous normal transactions and is flagged as **Normal**.
   - If the similarity falls below the threshold, it deviates from the norm significantly and is flagged as **Fraud**. *(Note: The code dynamically adjusts this logic in case an inversion is detected during threshold calculation).*

## Running the Application
Ensure you have the heavy `creditcard.csv` dataset present in the directory. You will also need standard data science requirements like `pandas`, `numpy`, and `streamlit`.

**To run the Web Dashboard:**
```bash
streamlit run app.py
```

**To run the Desktop Tkinter GUI:**
You can just double click `run_gui.bat` (if configured on Windows) or run:
```bash
python fraud_app.py
```

*Note: On the first run, the system will train itself and create an `hdc_model.pkl` file (around 350KB). Subsequent runs will instantly load this pre-trained model to save massive loading time.*
