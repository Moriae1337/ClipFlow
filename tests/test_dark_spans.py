import cv2
import numpy as np

from clipflow.scenes.adapters.thumbnails import dark_spans


def test_black_frames_are_found_and_a_subtitle_keeps_them_black(tmp_path):
    # Live 26092e2e: a draft showed the episode's black transitions.
    path = tmp_path / "clip.mp4"
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 10, (64, 36))
    for i in range(20):
        frame = np.full((36, 64, 3), 128 if i >= 10 else 0, np.uint8)
        if i < 10:
            frame[30:32, 28:34] = 255  # a small subtitle on black
        writer.write(frame)
    writer.release()

    [(start, end)] = dark_spans(path, [(0.0, 2.0)])
    assert abs(start) < 1e-6 and abs(end - 1.0) < 0.15
    assert dark_spans(path, [(1.2, 2.0)]) == []
