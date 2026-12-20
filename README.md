# Emotion Detect

**▶ Live preview:** https://edward05010.github.io/emotion-detect/

Detects emotions from a face using DeepFace, with a small web front-end.

## How it works
- `emotion_deepface.py` — Python script using DeepFace for facial emotion analysis
- `emotion-web/` — web interface

## Tech
- Python, DeepFace
- HTML/CSS/JavaScript

Built by [Vedant Chavan](https://github.com/Edward05010).

## Run locally

```bash
pip install -r requirements.txt
python emotion_deepface.py   # DeepFace approach (recommended)
# or
python emotion_detector.py   # custom Keras model in models/emotion_model.h5
```

Both scripts open your webcam (`VideoCapture(0)`) — run them from the repo root so the model path resolves. The DeepFace script is the main approach; the Keras script is the earlier custom-trained model kept for comparison.
