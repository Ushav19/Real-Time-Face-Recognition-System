"""
encode_faces.py — Run this ONCE (or whenever you add a new person).
Scans data/known_faces/, encodes every image, and saves encodings.pkl.

Usage:
    python encode_faces.py
"""

from src.encoder import build_encodings

if __name__ == "__main__":
    print("=" * 50)
    print("  Face Encoding Builder")
    print("=" * 50)
    print()
    print("Tip: Add person folders under data/known_faces/")
    print("     e.g. data/known_faces/Alice/photo1.jpg")
    print()

    encs, names = build_encodings(
        faces_dir="data/known_faces",
        out_file="data/encodings.pkl",
    )

    print()
    print("=" * 50)
    print(f"  Done! {len(names)} face(s) encoded.")
    print("  Run:  python main.py   to start recognition")
    print("=" * 50)
