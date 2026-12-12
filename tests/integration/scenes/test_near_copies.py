import cv2
import numpy as np

from clipflow.planning.near_copies import near_copy, swap_near_copies
from clipflow.scenes.adapters.thumbnails import shot_thumbnails


def options(*parts):
    return [[dict(shot_id=s, capacity=c) for s, c in part] for part in parts]


COPIES = {frozenset("ab")}


def similar(x, y):
    return frozenset((x, y)) in COPIES


def test_the_later_near_copy_is_swapped_for_a_spare_that_holds_as_long():
    proposal = dict(shot_ids=["a", "b", "d"], capacities=[2.0, 3.0, 2.0], chapter_durations=[7.0])
    swapped, swaps = swap_near_copies(proposal, options([("a", 2.0)], [("b", 3.0), ("s", 2.5), ("c", 3.5)],
                                                        [("d", 2.0)]), similar)
    assert swapped["shot_ids"] == ["a", "c", "d"] and swapped["capacities"] == [2.0, 3.5, 2.0]
    assert swapped["chapter_durations"] == [7.0]
    assert swaps == [dict(part_index=1, near_copy="b", replacement="c")]


def test_a_near_copy_without_a_spare_stays():
    proposal = dict(shot_ids=["a", "b"], capacities=[2.0, 3.0])
    swapped, swaps = swap_near_copies(proposal, options([("a", 2.0)], [("b", 3.0), ("s", 2.5)]), similar)
    assert swapped == proposal and swaps == []


def test_thumbnails_see_a_copy_through_brightness_and_bars_but_not_another_picture(tmp_path):
    rng = np.random.default_rng(0)
    first, other = (cv2.resize(rng.integers(40, 255, (6, 8), dtype=np.uint8), (80, 60)) for _ in range(2))
    path = tmp_path / "source.avi"
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 10, (120, 60))

    def frame(picture, bars):
        canvas = np.zeros((60, 120), np.uint8)
        canvas[:, 20:100] = picture if bars else 0
        if not bars:
            canvas[:, :] = cv2.resize(picture, (120, 60))
        return cv2.cvtColor(canvas, cv2.COLOR_GRAY2BGR)

    for picture, bars in ((first, True), (np.clip(first.astype(int) + 12, 0, 255).astype(np.uint8), False),
                          (other, True)):
        for _ in range(10):
            writer.write(frame(picture, bars))
    writer.release()

    thumbs = shot_thumbnails(path, dict(a=(0.0, 1.0), b=(1.0, 2.0), c=(2.0, 3.0)))
    assert near_copy(thumbs["a"], thumbs["b"])
    assert not near_copy(thumbs["a"], thumbs["c"])
    assert shot_thumbnails(tmp_path / "missing.avi", dict(a=(0.0, 1.0))) == {}
