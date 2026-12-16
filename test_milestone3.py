import os
import urllib.request
import json
import uuid
import torch
from app import MODEL, DEVICE, CLASSES, preprocess_and_extract

# Pick 3 real audio files from local_dataset
SAMPLE_FILES = [
    os.path.join("local_dataset", "dataset", "yes", os.listdir("local_dataset/dataset/yes")[0]),
    os.path.join("local_dataset", "dataset", "stop", os.listdir("local_dataset/dataset/stop")[0]),
    os.path.join("local_dataset", "dataset", "go", os.listdir("local_dataset/dataset/go")[0]),
]

def post_file(filepath, filename=None):
    filename = filename or os.path.basename(filepath)
    boundary = uuid.uuid4().hex
    with open(filepath, "rb") as f:
        file_bytes = f.read()

    body = (
        f"--{boundary}\r\n"
        f'Content-Disposition: form-data; name="audio"; filename="{filename}"\r\n'
        f"Content-Type: application/octet-stream\r\n\r\n"
    ).encode("utf-8") + file_bytes + f"\r\n--{boundary}--\r\n".encode("utf-8")

    req = urllib.request.Request(
        "http://127.0.0.1:5000/predict",
        data=body,
        headers={"Content-Type": f"multipart/form-data; boundary={boundary}"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req) as resp:
            return resp.status, json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read().decode("utf-8"))

print("=== 1. PARITY CHECK (Standalone Notebook Model vs. Flask App API) ===")
for path in SAMPLE_FILES:
    # Standalone inference (exact same logic as training/Colab notebook)
    tensor_in = preprocess_and_extract(path).to(DEVICE)
    with torch.no_grad():
        nb_probs = torch.softmax(MODEL(tensor_in), dim=1)[0].numpy()
    nb_dict = {c: round(float(p), 3) for c, p in zip(CLASSES, nb_probs)}

    # Flask HTTP API inference
    status, api_res = post_file(path)
    api_dict = {c: round(api_res["probabilities"][c], 3) for c in CLASSES}

    max_diff = max(abs(nb_dict[c] - api_dict[c]) for c in CLASSES)
    print(f"\nFile: {path}")
    print(f"  Notebook Probs (3 dp): {nb_dict}")
    print(f"  Flask API Probs (3 dp): {api_dict}")
    print(f"  Max Difference: {max_diff:.4f} | CPU Latency: {api_res['latency_ms']} ms")

print("\n=== 2. INVALID INPUT TEST (Text File Instead of Audio) ===")
with open("invalid_test.txt", "w") as f:
    f.write("This is not an audio file.")
status, err_res = post_file("invalid_test.txt")
os.remove("invalid_test.txt")
print(f"HTTP Status: {status} | Response: {err_res}")