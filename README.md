# QSVM — Quantum & Classical SVM for Deepfake Audio Detection

A research pipeline that benchmarks **Quantum Support Vector Machines (QSVM)** against classical SVMs for binary classification of real vs. fake (deepfake) audio. The workflow converts raw audio into mel-spectrogram images, then trains and evaluates a wide range of classical and quantum kernel configurations using 5-fold cross-validation.

---

## Project Structure

```
Paper 1/
├── mel_add.py      # Step 1 — Convert .wav files to mel-spectrogram images
├── svm_add.py      # Step 2a — Classical SVM benchmark (multiple kernels × PCA dims)
└── qsvm_add.py     # Step 2b — Quantum SVM benchmark (multiple feature maps × qubit configs)
```

---

## Pipeline Overview

```
Raw .wav files
      │
      ▼
mel_add.py  ──►  Mel-spectrogram images  (.png, 224×224)
                         │
              ┌──────────┴──────────┐
              ▼                     ▼
         svm_add.py           qsvm_add.py
    Classical SVM results    Quantum SVM results
    (svm_results.csv)        (qsvm_results.csv)
```

---

## Requirements

### Python Version
Python 3.8+

### Install dependencies

```bash
pip install numpy pandas Pillow scikit-learn librosa tqdm
```

For quantum support (required by `qsvm_add.py`):

```bash
pip install qiskit qiskit-machine-learning
```

> **Note:** Quantum simulations run on CPU via Qiskit's `StatevectorSampler`. Large qubit counts or repetitions will significantly increase runtime.

---

## Usage

### Step 1 — Generate Mel-Spectrogram Images

Converts `.wav` audio files into 224×224 grayscale mel-spectrogram images, organized into class subfolders (`0` = fake, `1` = real).

```bash
python mel_add.py \
  --label_file path/to/label.txt \
  --wav_dir    path/to/wav_files/ \
  --output_dir path/to/output_images/
```

**Arguments:**

| Argument | Required | Default | Description |
|---|---|---|---|
| `--label_file` | Yes | — | Path to a text file where each line is `<filename> <label>` (label `0` = real, `1` = fake) |
| `--wav_dir` | Yes | — | Directory containing `.wav` audio files |
| `--output_dir` | No | `output` | Directory to save the generated spectrogram images |

**Audio processing settings (hardcoded):**

| Parameter | Value |
|---|---|
| Sample rate | 16 000 Hz |
| Duration | 5 seconds |
| Mel bands | 128 |
| Output image size | 224 × 224 px |

---

### Step 2a — Classical SVM Benchmark

Trains 18 SVM configurations across 6 PCA dimensions (108 total experiments) with 5-fold cross-validation.

```bash
python svm_add.py \
  --input_dir  path/to/output_images/ \
  --samples    100 \
  --output_csv svm_results.csv
```

**Arguments:**

| Argument | Required | Default | Description |
|---|---|---|---|
| `--input_dir` | Yes | — | Directory with class subfolders of images (output from Step 1) |
| `--samples` | No | `100` | Number of images to sample per class |
| `--output_csv` | No | `svm_results.csv` | Path to save results |

**Kernels tested:** Linear, RBF, Polynomial (degree 2–4), Sigmoid

**PCA dimensions tested:** 2, 4, 6, 8, 10, 12

---

### Step 2b — Quantum SVM Benchmark

Trains 37 QSVM configurations (quantum and classical baselines) with 5-fold cross-validation.

```bash
python qsvm_add.py \
  --input_dir  path/to/output_images/ \
  --samples    100 \
  --output_csv qsvm_results.csv
```

**Arguments:**

| Argument | Required | Default | Description |
|---|---|---|---|
| `--input_dir` | Yes | — | Directory with class subfolders of images |
| `--samples` | No | `100` | Number of images to sample per class |
| `--output_csv` | No | `qsvm_results.csv` | Path to save results |

**Quantum feature maps tested:**

| Feature Map | Qubit counts | Repetitions | Entanglement |
|---|---|---|---|
| `ZZFeatureMap` | 2, 3, 4 | 1, 2, 3 | linear, full, circular |
| `PauliFeatureMap` | 2, 3, 4 | 1, 2 | linear, full |
| `RealAmplitudes` | 2, 3, 4 | 1, 2 | linear, full |
| `ZFeatureMap` | 2, 3, 4 | 1, 2 | — |

Classical baselines (RBF, Linear, Poly) are also included for direct comparison.

---

## Output

Both SVM scripts produce a CSV file sorted by mean accuracy. Each row represents one configuration across all cross-validation folds.

**Columns include:**

| Column | Description |
|---|---|
| `Configuration` | Unique name of the model/kernel config |
| `Mean_Accuracy` / `Std_Accuracy` | Mean and std accuracy (%) across folds |
| `Mean_Precision` / `Std_Precision` | Weighted precision |
| `Mean_Recall` / `Std_Recall` | Weighted recall |
| `Mean_F1_Score` / `Std_F1_Score` | Weighted F1 score |
| `Mean_FPR` / `Std_FPR` | False positive rate |
| `Mean_EER` / `Std_EER` | Equal error rate |
| `Mean_Margin_Rate` / `Std_Margin_Rate` | Average decision margin width |

`qsvm_results.csv` additionally includes `Feature_Map`, `Num_Qubits`, `Repetitions`, `Entanglement`, and `C_Parameter`.

---

## Image Preprocessing (inside SVM scripts)

Images are loaded as grayscale, resized to **64×64**, flattened, and normalized to [0, 1]. PCA is then applied before SVM training. All normalization parameters are fitted on training data only to prevent data leakage.

---

## Notes

- A minimum of **3 out of 5 folds** must succeed for a QSVM configuration to be included in the output CSV.
- Quantum simulations are run on a statevector simulator and can be slow, especially with higher qubit counts or repetitions. Start with small `--samples` values (e.g., 20–50) to validate your setup.
- The label file convention: `0` in the label file maps to **real** audio; `1` maps to **fake** audio (binary labels are inverted internally in `mel_add.py`).

---

## License

This code is released for academic and research purposes. If you use it in a publication, please cite accordingly.
