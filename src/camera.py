"""
camera.py — Webcam capture wrapper
Handles VideoCapture setup, frame reading, and cleanup.
"""

import cv2


class Camera:
    def __init__(self, src=0, width=1280, height=720):
        self.cap = cv2.VideoCapture(src)
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

        if not self.cap.isOpened():
            raise RuntimeError(f"[ERROR] Cannot open camera source: {src}")

        print(f"[INFO] Camera opened — source={src}  {width}x{height}")

    def read(self):
        """Return a single frame, or None if the camera fails."""
        ok, frame = self.cap.read()
        return frame if ok else None

    def release(self):
        """Cleanly release the camera resource."""
        self.cap.release()
        print("[INFO] Camera released")

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.release()
