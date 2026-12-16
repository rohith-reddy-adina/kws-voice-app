# Keyword Spotting 2D CNN (KWS2DCNN) Web Application

Standalone Flask web service that classifies 1-second spoken voice commands (`yes`, `no`, `up`, `down`, `stop`, `go`) using a trained PyTorch 2D CNN (`kws_cnn.pt`).

## Setup & Installation
```bash
python -m venv .venv
.venv\Scripts\activate
pip install flask torch librosa numpy imageio-ffmpeg scikit-learn
```

## Run the Web App
```bash
python app.py
```
Open `http://127.0.0.1:5000` in your browser to record live microphone audio or upload `.wav`, `.mp3`, or `.m4a` clips.

## Run Verification Tests
With `app.py` running in one terminal, open a second terminal and run:
```bash
python test_milestone3.py
```
