"""
tests/test_detector.py — Unit tests for face detection module.
Run: python -m pytest tests/
"""

import numpy as np
import pytest
from src.detector import detect_faces


def make_blank_frame(h=480, w=640):
    """Return a plain black BGR frame."""
    return np.zeros((h, w, 3), dtype=np.uint8)


def test_detect_returns_list():
    frame  = make_blank_frame()
    result = detect_faces(frame)
    assert isinstance(result, list), "detect_faces should return a list"


def test_detect_no_faces_on_blank():
    frame  = make_blank_frame()
    result = detect_faces(frame)
    assert len(result) == 0, "No faces expected in a blank frame"


def test_detect_result_format():
    """If any faces are found, each item should be a 4-element tuple."""
    frame  = make_blank_frame()
    result = detect_faces(frame)
    for item in result:
        assert len(item) == 4, "Each detection should be (top, right, bottom, left)"
        top, right, bottom, left = item
        assert top    >= 0
        assert left   >= 0
        assert bottom > top
        assert right  > left
