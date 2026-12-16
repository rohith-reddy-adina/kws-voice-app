import os
import subprocess
import tempfile
import time
import librosa
import numpy as np
import imageio_ffmpeg
import torch
import torch.nn as nn
from flask import Flask, render_template, request, jsonify

app = Flask(__name__)


class KWS2DCNN(nn.Module):
    def __init__(self, num_classes):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 16, kernel_size=3, padding=1),
            nn.BatchNorm2d(16),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(16, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d((4, 4))
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(0.35),
            nn.Linear(64 * 4 * 4, num_classes)
        )

    def forward(self, x):
        return self.classifier(self.features(x))


DEVICE = torch.device("cpu")
CKPT = torch.load("kws_cnn.pt", map_location=DEVICE, weights_only=True)
CLASSES = CKPT["classes"]
TARGET_SR = CKPT["target_sr"]
TARGET_LEN = CKPT["target_len"]
N_MELS = CKPT["n_mels"]
MEAN = CKPT["mean"]
STD = CKPT["std"]
CONF_THRESHOLD = CKPT["threshold"]

MODEL = KWS2DCNN(len(CLASSES)).to(DEVICE)
MODEL.load_state_dict(CKPT["model_state"])
MODEL.eval()

FFMPEG_EXE = imageio_ffmpeg.get_ffmpeg_exe()
COMMAND_CLASSES = {"yes", "no", "up", "down", "stop", "go"}


def load_audio_ffmpeg(filepath, sr=TARGET_SR):
    cmd = [
        FFMPEG_EXE, "-v", "quiet", "-i", filepath,
        "-f", "f32le", "-acodec", "pcm_f32le",
        "-ac", "1", "-ar", str(sr), "-"
    ]
    res = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    if res.returncode != 0 or len(res.stdout) == 0:
        raise ValueError("Invalid or unreadable audio file. Please upload a valid WAV, WebM, MP3, or OGG recording.")
    return np.frombuffer(res.stdout, dtype=np.float32)


def preprocess_and_extract(filepath):
    y = load_audio_ffmpeg(filepath, sr=TARGET_SR)

    if len(y) > 0:
        y_trimmed, _ = librosa.effects.trim(y, top_db=25)
        if len(y_trimmed) > int(0.15 * TARGET_SR):
            y = y_trimmed

    if len(y) < TARGET_LEN:
        pad_total = TARGET_LEN - len(y)
        y = np.pad(y, (pad_total // 2, pad_total - pad_total // 2), mode="constant")
    elif len(y) > TARGET_LEN:
        start = (len(y) - TARGET_LEN) // 2
        y = y[start : start + TARGET_LEN]

    max_val = np.max(np.abs(y))
    if max_val > 1e-4:
        y = y / max_val

    mel = librosa.feature.melspectrogram(
        y=y, sr=TARGET_SR, n_fft=512, hop_length=512, n_mels=N_MELS
    )
    log_mel = librosa.power_to_db(mel, ref=np.max).astype(np.float32)
    norm_mel = (log_mel - MEAN) / STD
    return torch.tensor(norm_mel[np.newaxis, np.newaxis, :, :], dtype=torch.float32)


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():
    if "audio" not in request.files or request.files["audio"].filename == "":
        return jsonify({"error": "No audio file provided."}), 400

    audio_file = request.files["audio"]
    suffix = os.path.splitext(audio_file.filename)[1] or ".webm"

    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        audio_file.save(tmp.name)
        tmp_path = tmp.name

    try:
        t0 = time.perf_counter()
        tensor_in = preprocess_and_extract(tmp_path).to(DEVICE)
        with torch.no_grad():
            logits = MODEL(tensor_in)
            probs = torch.softmax(logits, dim=1)[0].numpy()
        latency_ms = (time.perf_counter() - t0) * 1000.0

        pred_idx = int(np.argmax(probs))
        pred_label = CLASSES[pred_idx]
        confidence = float(probs[pred_idx])

        if pred_label in COMMAND_CLASSES and confidence >= CONF_THRESHOLD:
            detected = True
            display_text = f"COMMAND DETECTED: {pred_label.upper()}"
        else:
            detected = False
            display_text = "No command detected"

        return jsonify({
            "detected": detected,
            "display_text": display_text,
            "raw_label": pred_label,
            "confidence": round(confidence * 100, 1),
            "probabilities": {cls: round(float(p), 4) for cls, p in zip(CLASSES, probs)},
            "latency_ms": round(latency_ms, 1)
        })
    except ValueError as e:
        return jsonify({"error": str(e)}), 400
    except Exception:
        return jsonify({"error": "Unable to process uploaded file. Ensure it is a supported audio clip."}), 400
    finally:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=False)