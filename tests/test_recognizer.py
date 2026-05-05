"""
tests/test_recognizer.py — Unit tests for the recognizer module.
"""

import numpy as np
import pytest
from src.recognizer import recognize


def make_blank_frame():
    return np.zeros((480, 640, 3), dtype=np.uint8)


def test_recognize_no_locations():
    frame   = make_blank_frame()
    results = recognize(frame, [], [], [])
    assert results == [], "Empty locations should return empty results"


def test_recognize_returns_dicts():
    frame    = make_blank_frame()
    fake_loc = [(50, 150, 150, 50)]     # one fake bounding box
    fake_enc = [np.random.rand(128)]    # one random 128-D encoding
    results  = recognize(frame, fake_loc, fake_enc, ["Alice"])
    assert isinstance(results, list)
    for r in results:
        assert "name"       in r
        assert "confidence" in r
        assert "box"        in r


def test_recognize_unknown_with_no_encodings():
    frame    = make_blank_frame()
    fake_loc = [(50, 150, 150, 50)]
    results  = recognize(frame, fake_loc, [], [])
    assert results[0]["name"] == "Unknown"
    assert results[0]["confidence"] == 0.0
