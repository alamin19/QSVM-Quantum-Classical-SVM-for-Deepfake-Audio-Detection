import os
import librosa
import numpy as np
from PIL import Image
from tqdm import tqdm
import time
import warnings
import argparse

warnings.filterwarnings('ignore')

# Argument parser
parser = argparse.ArgumentParser(description="Convert audio files to mel-spectrogram images.")
parser.add_argument('--label_file', type=str, required=True, help='Path to label file (e.g., laabel.text)')
parser.add_argument('--wav_dir', type=str, required=True, help='Directory containing .wav files')
parser.add_argument('--output_dir', type=str, default='output', help='Directory to save mel-spectrogram images')
args = parser.parse_args()

# Constants
SAMPLE_RATE = 16000
DURATION = 5
N_MELS = 128
IMG_SIZE = (224, 224)

# Output folders
os.makedirs(os.path.join(args.output_dir, "0"), exist_ok=True)  # fake
os.makedirs(os.path.join(args.output_dir, "1"), exist_ok=True)  # real

# Load label file and build list of (file_path, binary_label)
file_items = []
with open(args.label_file, 'r') as f:
    for line in f:
        parts = line.strip().split()
        if len(parts) != 2:
            continue
        filename, label = parts
        filepath = os.path.join(args.wav_dir, filename)
        binary_label = 1 if label == '0' else 0  # 0 = real, 1 = fake
        if os.path.exists(filepath):
            file_items.append((filepath, binary_label))
        else:
            print(f"Warning: file {filepath} not found.")

total_files = len(file_items)

# Convert audio to mel spectrogram image
def save_mel_image(file_path, output_path):
    y, sr = librosa.load(file_path, sr=SAMPLE_RATE, duration=DURATION)
    mel_spec = librosa.feature.melspectrogram(y=y, sr=sr, n_mels=N_MELS)
    mel_db = librosa.power_to_db(mel_spec, ref=np.max)
    mel_norm = (mel_db - mel_db.min()) / (mel_db.max() - mel_db.min())
    mel_img = Image.fromarray((mel_norm * 255).astype(np.uint8))
    mel_img = mel_img.resize(IMG_SIZE)
    mel_img.save(output_path)

# Process files
start_time = time.time()
with tqdm(total=total_files, desc="Processing files", unit="file") as pbar:
    for i, (file_path, label) in enumerate(file_items):
        file_name = os.path.splitext(os.path.basename(file_path))[0]
        output_path = os.path.join(args.output_dir, str(label), file_name + ".png")
        try:
            save_mel_image(file_path, output_path)
        except Exception as e:
            print(f"Error processing {file_path}: {e}")
        pbar.update(1)

        if i > 0 and i % 100 == 0:
            elapsed = time.time() - start_time
            avg_time = elapsed / (i + 1)
            eta = avg_time * (total_files - i - 1)
            print(f"[{i}/{total_files}] Elapsed: {elapsed:.1f}s | Avg: {avg_time:.2f}s/file | ETA: {eta:.1f}s")

total_time = time.time() - start_time
print(f"Done! Processed {total_files} files in {total_time:.1f} seconds.")
