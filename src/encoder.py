"""
encoder.py — Build and load face encodings from the known_faces/ directory.
Each person gets a subfolder; all images inside are encoded and saved to .pkl.
"""

import os
import pickle

import face_recognition


SUPPORTED_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def build_encodings(
    faces_dir: str = "data/known_faces",
    out_file:  str = "data/encodings.pkl",
) -> tuple:
    """
    Scan faces_dir for person subfolders, encode every image, and save.

    Directory layout expected:
        known_faces/
            Alice/
                photo1.jpg
                photo2.jpg
            Bob/
                photo1.jpg

    Returns:
        (encodings_list, names_list)
    """
    known_encodings = []
    known_names     = []

    if not os.path.isdir(faces_dir):
        raise FileNotFoundError(f"[ERROR] Faces directory not found: {faces_dir}")

    persons = [p for p in os.listdir(faces_dir)
               if os.path.isdir(os.path.join(faces_dir, p))]

    if not persons:
        print("[WARNING] No person subfolders found in", faces_dir)
        return [], []

    print(f"[INFO] Encoding {len(persons)} person(s) ...")

    for person_name in sorted(persons):
        person_path = os.path.join(faces_dir, person_name)
        encoded     = 0

        for img_file in os.listdir(person_path):
            ext = os.path.splitext(img_file)[1].lower()
            if ext not in SUPPORTED_EXTS:
                continue

            img_path = os.path.join(person_path, img_file)
            try:
                image     = face_recognition.load_image_file(img_path)
                encodings = face_recognition.face_encodings(image)

                if encodings:
                    known_encodings.append(encodings[0])
                    known_names.append(person_name)
                    encoded += 1
                else:
                    print(f"  [WARN] No face detected in {img_file} — skipped")

            except Exception as e:
                print(f"  [WARN] Could not process {img_file}: {e}")

        print(f"  {person_name}: {encoded} encoding(s)")

    os.makedirs(os.path.dirname(out_file), exist_ok=True)
    with open(out_file, "wb") as f:
        pickle.dump((known_encodings, known_names), f)

    print(f"[DONE] Saved {len(known_names)} total encoding(s) → {out_file}")
    return known_encodings, known_names


def load_encodings(path: str = "data/encodings.pkl") -> tuple:
    """Load previously saved encodings from a .pkl file."""
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"[ERROR] Encodings file not found: {path}\n"
            "Run encode_faces.py first."
        )
    with open(path, "rb") as f:
        encodings, names = pickle.load(f)
    print(f"[INFO] Loaded {len(names)} face encoding(s) from {path}")
    return encodings, names
