"""
detector.py — Face location detection.
Uses HOG (CPU-friendly) or CNN (GPU-accelerated) model via dlib/face_recognition.
"""

import cv2
import face_recognition


def detect_faces(frame, model="hog", scale=0.5):
    """
    Detect face bounding boxes in a video frame.

    Args:
        frame: BGR image (numpy array from OpenCV)
        model: "hog" for CPU speed, "cnn" for GPU accuracy
        scale: resize factor before detection (smaller = faster)

    Returns:
        List of (top, right, bottom, left) tuples scaled back to original size.
    """
    # Shrink for speed
    small = cv2.resize(frame, (0, 0), fx=scale, fy=scale)
    rgb   = cv2.cvtColor(small, cv2.COLOR_BGR2RGB)

    locations = face_recognition.face_locations(rgb, model=model)

    # Scale coordinates back to original frame size
    scaled = []
    for (top, right, bottom, left) in locations:
        scaled.append((
            int(top    / scale),
            int(right  / scale),
            int(bottom / scale),
            int(left   / scale),
        ))

    return scaled
