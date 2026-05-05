"""
utils.py — Shared drawing helpers, FPS counter, and snapshot saver.
"""

import os
import time
import datetime

import cv2


# ── Drawing ──────────────────────────────────────────────────────────────────

COLOR_KNOWN   = (0, 200, 80)   # green  — recognized face
COLOR_UNKNOWN = (0, 60, 220)   # red    — unknown face
FONT          = cv2.FONT_HERSHEY_SIMPLEX


def draw_results(frame, results: list):
    """
    Draw bounding boxes and name labels on the frame.

    Each result dict must have keys: name, confidence, box (top,right,bottom,left).
    """
    for r in results:
        top, right, bottom, left = r["box"]
        color = COLOR_KNOWN if r["name"] != "Unknown" else COLOR_UNKNOWN
        label = f"{r['name']}  {r['confidence']}%" if r["confidence"] else "Unknown"

        # Bounding box
        cv2.rectangle(frame, (left, top), (right, bottom), color, 2)

        # Label background bar
        cv2.rectangle(frame, (left, bottom - 28), (right, bottom), color, cv2.FILLED)

        # Label text
        cv2.putText(
            frame, label, (left + 5, bottom - 8),
            FONT, 0.55, (255, 255, 255), 1, cv2.LINE_AA,
        )

    return frame


def draw_hud(frame, fps: float, face_count: int):
    """Overlay FPS and detection count in the top-left corner."""
    cv2.putText(
        frame, f"FPS: {fps:.1f}  Faces: {face_count}",
        (10, 28), FONT, 0.65, (255, 255, 255), 2, cv2.LINE_AA,
    )
    cv2.putText(
        frame, f"FPS: {fps:.1f}  Faces: {face_count}",
        (10, 28), FONT, 0.65, (30, 30, 30), 1, cv2.LINE_AA,
    )
    return frame


# ── FPS counter ───────────────────────────────────────────────────────────────

class FPSCounter:
    """Rolling FPS calculator."""

    def __init__(self, window: int = 30):
        self._times  = []
        self._window = window

    def tick(self):
        self._times.append(time.time())
        if len(self._times) > self._window:
            self._times.pop(0)

    def fps(self) -> float:
        if len(self._times) < 2:
            return 0.0
        elapsed = self._times[-1] - self._times[0]
        return round((len(self._times) - 1) / elapsed, 1) if elapsed > 0 else 0.0


# ── Snapshot saver ────────────────────────────────────────────────────────────

def save_snapshot(frame, name: str, out_dir: str = "data/snapshots") -> str:
    """
    Save a cropped or full frame to disk when a face is recognized.
    Returns the file path.
    """
    os.makedirs(out_dir, exist_ok=True)
    ts       = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    filename = f"{name}_{ts}.jpg"
    path     = os.path.join(out_dir, filename)
    cv2.imwrite(path, frame)
    return path
