"""
recognizer.py — Match detected face locations against known encodings.
Returns name, confidence score, and bounding box for each detected face.
"""

import cv2
import face_recognition
import numpy as np


def recognize(
    frame,
    locations: list,
    known_encodings: list,
    known_names: list,
    tolerance: float = 0.5,
) -> list:
    """
    Match faces found in `locations` against the known encodings database.

    Args:
        frame:           BGR frame from OpenCV
        locations:       list of (top, right, bottom, left) from detector.py
        known_encodings: list of 128-D numpy arrays
        known_names:     list of person name strings
        tolerance:       0.4 = strict, 0.5 = balanced, 0.6 = lenient

    Returns:
        List of dicts:
            {
                "name":       str   — person name or "Unknown"
                "confidence": float — 0–100 (higher = more certain match)
                "box":        tuple — (top, right, bottom, left)
            }
    """
    if not locations:
        return []

    rgb       = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    encodings = face_recognition.face_encodings(rgb, locations)

    results = []
    for enc, loc in zip(encodings, locations):
        name       = "Unknown"
        confidence = 0.0

        if known_encodings:
            matches   = face_recognition.compare_faces(
                            known_encodings, enc, tolerance=tolerance)
            distances = face_recognition.face_distance(known_encodings, enc)

            if True in matches:
                best_idx   = int(np.argmin(distances))
                if matches[best_idx]:
                    name       = known_names[best_idx]
                    confidence = round((1.0 - distances[best_idx]) * 100, 1)

        results.append({
            "name":       name,
            "confidence": confidence,
            "box":        loc,
        })

    return results
