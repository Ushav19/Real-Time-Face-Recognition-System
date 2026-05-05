"""
preprocessor.py — Frame preprocessing for improved recognition accuracy.
Applies histogram equalization to handle poor or varied lighting conditions.
"""

import cv2


def equalize_lighting(frame):
    """
    Improve brightness consistency using YUV histogram equalization.
    Works well for indoor lighting variations and dim environments.
    """
    yuv = cv2.cvtColor(frame, cv2.COLOR_BGR2YUV)
    yuv[:, :, 0] = cv2.equalizeHist(yuv[:, :, 0])
    return cv2.cvtColor(yuv, cv2.COLOR_YUV2BGR)


def resize_frame(frame, scale=0.5):
    """
    Downscale frame before detection for faster processing.
    Lower scale = faster but less accurate.
    Typical values: 0.25 (fast), 0.5 (balanced), 0.75 (accurate).
    """
    return cv2.resize(frame, (0, 0), fx=scale, fy=scale)


def preprocess(frame, equalize=True, scale=None):
    """
    Full preprocessing pipeline.
    - equalize: apply histogram equalization
    - scale: optional resize (None = no resize)
    """
    if equalize:
        frame = equalize_lighting(frame)
    if scale is not None:
        frame = resize_frame(frame, scale)
    return frame
