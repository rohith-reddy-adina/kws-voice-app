import os
import subprocess
import zipfile
import librosa
import numpy as np
import imageio_ffmpeg
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
from sklearn.model_selection import train_test_split

ZIP_PATH = "dataset.zip"
EXTRACT_DIR = "local_dataset"
TARGET_SR = 16000
TARGET_LEN = 16000
N_MELS = 64
RANDOM_STATE = 42
FFMPEG_EXE = imageio_ffmpeg.get_ffmpeg_exe()

torch.manual_seed(RANDOM_STATE)
np.random.seed(RANDOM_STATE)


def load_audio_ffmpeg(filepath, sr=TARGET_SR):
    cmd = [
        FFMPEG_EXE, "-v", "quiet", "-i", filepath,
        "-f", "f32le", "-acodec", "pcm_f32le",
        "-ac", "1", "-ar", str(sr), "-"
    ]
    raw = subprocess.run(cmd, stdout=subprocess.PIPE, check=True).stdout
    return np.frombuffer(raw, dtype=np.float32)


def audio_to_mel(y):
    mel = librosa.feature.melspectrogram(
        y=y, sr=TARGET_SR, n_fft=512, hop_length=512, n_mels=N_MELS
    )
    log_mel = librosa.power_to_db(mel, ref=np.max)
    return log_mel.astype(np.float32)  # Shape: (64, 32)


def spec_augment(mel, rng):
    aug = mel.copy()
    # Frequency masking
    f_width = int(rng.integers(2, 8))
    f0 = int(rng.integers(0, N_MELS - f_width))
    aug[f0 : f0 + f_width, :] = aug.min()
    # Time masking
    t_width = int(rng.integers(2, 6))
    t0 = int(rng.integers(0, aug.shape[1] - t_width))
    aug[:, t0 : t0 + t_width] = aug.min()
    return aug


class KWS2DCNN(nn.Module):
    def __init__(self, num_classes):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 16, kernel_size=3, padding=1),
            nn.BatchNorm2d(16),
            nn.ReLU(),
            nn.MaxPool2d(2),  # -> (16, 32, 16)

            nn.Conv2d(16, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(2),  # -> (32, 16, 8)

            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d((4, 4))  # Preserves 4x4 time-frequency grid
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(0.35),
            nn.Linear(64 * 4 * 4, num_classes)
        )

    def forward(self, x):
        return self.classifier(self.features(x))


if __name__ == "__main__":
    if not os.path.exists(EXTRACT_DIR):
        with zipfile.ZipFile(ZIP_PATH, "r") as zf:
            zf.extractall(EXTRACT_DIR)

    data_root = os.path.join(EXTRACT_DIR, "dataset")
    classes = sorted([d for d in os.listdir(data_root) if os.path.isdir(os.path.join(data_root, d))])

    raw_audio, raw_labels = [], []
    for idx, label in enumerate(classes):
        class_dir = os.path.join(data_root, label)
        for fname in os.listdir(class_dir):
            if fname.startswith("."):
                continue
            y = load_audio_ffmpeg(os.path.join(class_dir, fname), sr=TARGET_SR)
            if label != "silence" and len(y) > 0:
                y_trim, _ = librosa.effects.trim(y, top_db=25)
                if len(y_trim) > int(0.15 * TARGET_SR):
                    y = y_trim
            if len(y) < TARGET_LEN:
                pad = TARGET_LEN - len(y)
                y = np.pad(y, (pad // 2, pad - pad // 2))
            else:
                start = (len(y) - TARGET_LEN) // 2
                y = y[start : start + TARGET_LEN]
            if np.max(np.abs(y)) > 1e-4 and label != "silence":
                y = y / np.max(np.abs(y))

            raw_audio.append(y)
            raw_labels.append(idx)

    # Split raw clips FIRST to prevent data leakage into validation
    train_audio, val_audio, train_labels, val_labels = train_test_split(
        raw_audio, raw_labels, test_size=0.2, stratify=raw_labels, random_state=RANDOM_STATE
    )

    rng = np.random.default_rng(RANDOM_STATE)
    X_train_list, y_train_list = [], []

    for y, idx in zip(train_audio, train_labels):
        base_mel = audio_to_mel(y)
        X_train_list.append(base_mel)
        y_train_list.append(idx)

        # 1. Gaussian noise
        X_train_list.append(audio_to_mel(y + 0.005 * rng.normal(size=len(y)).astype(np.float32)))
        y_train_list.append(idx)

        # 2. Time shift (+/- 120ms)
        shift = int(rng.integers(-1920, 1920))
        X_train_list.append(audio_to_mel(np.roll(y, shift)))
        y_train_list.append(idx)

        # 3. Volume/gain perturbation + slight noise
        gain = float(rng.uniform(0.75, 1.15))
        X_train_list.append(audio_to_mel(np.clip(y * gain, -1.0, 1.0)))
        y_train_list.append(idx)

        # 4. SpecAugment (time & frequency masking)
        X_train_list.append(spec_augment(base_mel, rng))
        y_train_list.append(idx)

    X_train = np.stack(X_train_list)[:, np.newaxis, :, :]
    y_train = np.array(y_train_list, dtype=np.int64)

    X_val = np.stack([audio_to_mel(y) for y in val_audio])[:, np.newaxis, :, :]
    y_val = np.array(val_labels, dtype=np.int64)

    mean = float(X_train.mean())
    std = float(X_train.std() + 1e-6)
    X_train = (X_train - mean) / std
    X_val = (X_val - mean) / std

    train_loader = DataLoader(TensorDataset(torch.tensor(X_train), torch.tensor(y_train)), batch_size=32, shuffle=True)
    val_loader = DataLoader(TensorDataset(torch.tensor(X_val), torch.tensor(y_val)), batch_size=32)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = KWS2DCNN(len(classes)).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-2)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=60)
    criterion = nn.CrossEntropyLoss()

    best_acc = 0.0
    for epoch in range(60):
        model.train()
        for bx, by in train_loader:
            bx, by = bx.to(device), by.to(device)
            optimizer.zero_grad()
            loss = criterion(model(bx), by)
            loss.backward()
            optimizer.step()
        scheduler.step()

        model.eval()
        correct, total = 0, 0
        with torch.no_grad():
            for bx, by in val_loader:
                bx, by = bx.to(device), by.to(device)
                preds = model(bx).argmax(dim=1)
                correct += (preds == by).sum().item()
                total += by.size(0)
        val_acc = correct / total
        if val_acc >= best_acc:
            best_acc = val_acc
            torch.save({
                "model_state": model.state_dict(),
                "classes": classes,
                "target_sr": TARGET_SR,
                "target_len": TARGET_LEN,
                "n_mels": N_MELS,
                "mean": mean,
                "std": std,
                "threshold": 0.55
            }, "kws_cnn.pt")

    print(f"Training complete! Best True Val Accuracy: {best_acc:.2%}")