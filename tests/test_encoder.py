"""
tests/test_encoder.py — Tests for the encoder and loader.
"""

import os
import pickle
import tempfile
import numpy as np
import pytest
from src.encoder import load_encodings


def test_load_encodings_missing_file():
    with pytest.raises(FileNotFoundError):
        load_encodings("non_existent_path.pkl")


def test_load_encodings_valid(tmp_path):
    enc_path = tmp_path / "test_enc.pkl"
    fake_encs  = [np.random.rand(128), np.random.rand(128)]
    fake_names = ["Alice", "Bob"]
    with open(enc_path, "wb") as f:
        pickle.dump((fake_encs, fake_names), f)

    encs, names = load_encodings(str(enc_path))
    assert len(encs)  == 2
    assert len(names) == 2
    assert names[0]   == "Alice"
    assert names[1]   == "Bob"
