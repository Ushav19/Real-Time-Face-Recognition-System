# Real-Time Face Recognition System

A production-ready face recognition system built with Python, OpenCV, and dlib.
Supports live webcam detection, browser streaming, SQLite logging, and Docker deployment.

---

## Quick Start

### 1. Install dependencies
```bash
python -m venv venv
source venv/bin/activate       # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Add known faces
```
data/known_faces/
    Alice/
        photo1.jpg
        photo2.jpg
    Bob/
        photo1.jpg
```

### 3. Encode faces (run once)
```bash
python encode_faces.py
```

### 4. Run (desktop mode)
```bash
python main.py
```

### 5. Run (web browser mode)
```bash
python web/app.py
# Open http://localhost:5000
```

---

## Controls (desktop mode)

| Key | Action             |
|-----|--------------------|
| `Q` | Quit               |
| `S` | Save snapshot      |
| `R` | Reload encodings   |

---

## Project Structure

```
face_recognition_project/
├── src/
│   ├── camera.py         # Webcam wrapper
│   ├── preprocessor.py   # Lighting equalization
│   ├── detector.py       # Face location (HOG/CNN)
│   ├── recognizer.py     # Identity matching
│   ├── encoder.py        # Build/load encodings
│   ├── logger.py         # SQLite event logging
│   └── utils.py          # Drawing helpers, FPS counter
├── web/
│   ├── app.py            # Flask web server
│   ├── templates/        # HTML templates
│   └── static/           # CSS + JS
├── data/
│   ├── known_faces/      # One subfolder per person
│   ├── encodings.pkl     # Auto-generated
│   ├── recognition_log.db
│   └── snapshots/
├── config/
│   ├── settings.yaml     # All tuning parameters
│   └── .env.example
├── tests/                # pytest unit tests
├── main.py               # Desktop entry point
├── encode_faces.py       # Encoding builder
├── requirements.txt
└── Dockerfile
```

---

## Configuration (`config/settings.yaml`)

| Setting              | Default | Description                          |
|----------------------|---------|--------------------------------------|
| `camera.source`      | `0`     | Webcam index or RTSP URL             |
| `detection.model`    | `hog`   | `hog` (CPU) or `cnn` (GPU)           |
| `detection.scale`    | `0.5`   | Frame resize ratio before detection  |
| `detection.every_n`  | `3`     | Process every Nth frame              |
| `detection.tolerance`| `0.5`   | Match threshold (lower = stricter)   |

---

## Docker

```bash
# Build and run
docker-compose up --build

# Run in background
docker-compose up -d
```

---

## Run Tests

```bash
python -m pytest tests/ -v
```

---

## Adding a New Person

1. Create a folder: `data/known_faces/NewName/`
2. Copy 3–10 clear face photos inside it
3. Run: `python encode_faces.py`
4. Run: `python main.py`

---

## Tech Stack

- Python 3.9+
- OpenCV — video capture, drawing
- face-recognition + dlib — detection & recognition
- Flask — web streaming
- SQLite — event logging
- Docker — deployment
