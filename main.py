"""
main.py — Real-Time Face Recognition System
Entry point for desktop / terminal mode.

Usage:
    python main.py

Controls:
    Q  — quit
    S  — save snapshot of current frame
    R  — reload encodings (add new people without restarting)
"""

import sys
import cv2
import yaml

from src.camera       import Camera
from src.preprocessor import equalize_lighting
from src.detector     import detect_faces
from src.recognizer   import recognize
from src.logger       import init_db, log_event
from src.encoder      import load_encodings
from src.utils        import draw_results, draw_hud, FPSCounter, save_snapshot


def load_config(path: str = "config/settings.yaml") -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


def main():
    print("=" * 55)
    print("  Real-Time Face Recognition System")
    print("  Press  Q = quit | S = snapshot | R = reload faces")
    print("=" * 55)

    # ── Load config ──────────────────────────────────────────
    cfg     = load_config()
    det_cfg = cfg["detection"]
    cam_cfg = cfg["camera"]
    pre_cfg = cfg["preprocessing"]
    paths   = cfg["paths"]

    # ── Load encodings ───────────────────────────────────────
    try:
        known_encodings, known_names = load_encodings(paths["encodings"])
    except FileNotFoundError as e:
        print(e)
        sys.exit(1)

    # ── Init DB & camera ─────────────────────────────────────
    init_db(paths["db"])

    try:
        cam = Camera(
            src    = cam_cfg["source"],
            width  = cam_cfg["width"],
            height = cam_cfg["height"],
        )
    except RuntimeError as e:
        print(e)
        sys.exit(1)

    fps_counter = FPSCounter()
    frame_count = 0
    last_results = []

    # ── Main loop ────────────────────────────────────────────
    while True:
        frame = cam.read()
        if frame is None:
            print("[ERROR] Lost camera feed — exiting")
            break

        # Preprocessing
        if pre_cfg.get("equalize_lighting", True):
            frame = equalize_lighting(frame)

        frame_count += 1

        # Run detection + recognition every N frames
        if frame_count % det_cfg["every_n"] == 0:
            locations    = detect_faces(
                frame,
                model = det_cfg["model"],
                scale = det_cfg["scale"],
            )
            last_results = recognize(
                frame,
                locations,
                known_encodings,
                known_names,
                tolerance = det_cfg["tolerance"],
            )

            # Log recognized (non-unknown) faces
            for r in last_results:
                if r["name"] != "Unknown":
                    log_event(r["name"], r["confidence"], paths["db"])

        # Draw on a copy so raw frame stays clean for snapshot
        display = frame.copy()
        draw_results(display, last_results)
        fps_counter.tick()
        draw_hud(display, fps_counter.fps(), len(last_results))

        cv2.imshow("Face Recognition — Q quit | S snap | R reload", display)

        key = cv2.waitKey(1) & 0xFF

        if key == ord("q"):
            print("[INFO] Quit requested")
            break

        elif key == ord("s"):
            path = save_snapshot(display, "snapshot", paths["snapshots"])
            print(f"[INFO] Snapshot saved: {path}")

        elif key == ord("r"):
            print("[INFO] Reloading encodings ...")
            try:
                known_encodings, known_names = load_encodings(paths["encodings"])
            except FileNotFoundError as e:
                print(e)

    cam.release()
    cv2.destroyAllWindows()
    print("[INFO] Stopped.")


if __name__ == "__main__":
    main()
