"""
web/app.py — Flask web server for browser-based live stream.

Usage:
    cd face_recognition_project
    python web/app.py

Then open: http://localhost:5000
"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import cv2
import yaml
from flask import Flask, Response, render_template, jsonify

from src.camera       import Camera
from src.preprocessor import equalize_lighting
from src.detector     import detect_faces
from src.recognizer   import recognize
from src.logger       import init_db, log_event, get_recent_events, get_summary
from src.encoder      import load_encodings
from src.utils        import draw_results, draw_hud, FPSCounter


# ── Config ───────────────────────────────────────────────────────────────────
with open("config/settings.yaml") as f:
    cfg = yaml.safe_load(f)

det_cfg = cfg["detection"]
cam_cfg = cfg["camera"]
pre_cfg = cfg["preprocessing"]
paths   = cfg["paths"]
web_cfg = cfg["web"]

# ── Global state ─────────────────────────────────────────────────────────────
known_encodings, known_names = load_encodings(paths["encodings"])
init_db(paths["db"])

app = Flask(__name__)


# ── Video generator ───────────────────────────────────────────────────────────
def generate_frames():
    """Yield MJPEG frames for the /video_feed route."""
    cam         = Camera(cam_cfg["source"], cam_cfg["width"], cam_cfg["height"])
    fps_counter = FPSCounter()
    frame_count = 0
    last_results = []

    try:
        while True:
            frame = cam.read()
            if frame is None:
                break

            if pre_cfg.get("equalize_lighting", True):
                frame = equalize_lighting(frame)

            frame_count += 1

            if frame_count % det_cfg["every_n"] == 0:
                locs         = detect_faces(frame, det_cfg["model"], det_cfg["scale"])
                last_results = recognize(frame, locs, known_encodings, known_names,
                                         det_cfg["tolerance"])
                for r in last_results:
                    if r["name"] != "Unknown":
                        log_event(r["name"], r["confidence"], paths["db"])

            display = frame.copy()
            draw_results(display, last_results)
            fps_counter.tick()
            draw_hud(display, fps_counter.fps(), len(last_results))

            _, buffer = cv2.imencode(".jpg", display, [cv2.IMWRITE_JPEG_QUALITY, 85])
            yield (
                b"--frame\r\n"
                b"Content-Type: image/jpeg\r\n\r\n"
                + buffer.tobytes()
                + b"\r\n"
            )
    finally:
        cam.release()


# ── Routes ────────────────────────────────────────────────────────────────────
@app.route("/")
def index():
    return render_template("index.html")


@app.route("/video_feed")
def video_feed():
    return Response(
        generate_frames(),
        mimetype="multipart/x-mixed-replace; boundary=frame",
    )


@app.route("/api/events")
def api_events():
    return jsonify(get_recent_events(limit=30, db_path=paths["db"]))


@app.route("/api/summary")
def api_summary():
    return jsonify(get_summary(db_path=paths["db"]))


# ── Run ───────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    print(f"[INFO] Starting web server → http://{web_cfg['host']}:{web_cfg['port']}")
    app.run(
        host  = web_cfg["host"],
        port  = web_cfg["port"],
        debug = web_cfg["debug"],
    )
