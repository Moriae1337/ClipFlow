"""Small grey thumbnails of source shots for near-copy checks."""

import cv2
import numpy as np


def shot_thumbnails(video, spans: dict) -> dict:
    """Three border-cropped 16x16 thumbnails per shot, each zero-mean and unit-length.

    :param spans: Source-time ``(start, end)`` seconds by shot id.
    :returns: A ``(3, 256)`` array by shot id; shots whose frames cannot be read are left out.
    """
    capture, result = cv2.VideoCapture(str(video)), {}
    try:
        for sid, (a, b) in spans.items():
            rows = []
            for q in (0.2, 0.5, 0.8):
                capture.set(cv2.CAP_PROP_POS_MSEC, (a + (b - a) * q) * 1000)
                ok, frame = capture.read()
                if not ok:
                    break
                grey = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                # Pillarbox bars would make every letterboxed pair look alike.
                ys, xs = np.where(grey.max(axis=1) > 24)[0], np.where(grey.max(axis=0) > 24)[0]
                if len(ys) and len(xs):
                    grey = grey[ys[0]:ys[-1] + 1, xs[0]:xs[-1] + 1]
                v = cv2.resize(grey, (16, 16), interpolation=cv2.INTER_AREA).astype(float).ravel()
                v -= v.mean()
                rows.append(v / (np.linalg.norm(v) or 1.0))
            if len(rows) == 3:
                result[sid] = np.stack(rows)
    finally:
        capture.release()
    return result
