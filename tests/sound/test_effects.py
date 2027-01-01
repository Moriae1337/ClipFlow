import shutil

import numpy as np
import pytest

from clipflow import sfx


def test_there_are_ten():
    assert len(sfx.EXAMPLES) == 10


@pytest.mark.parametrize("name", sfx.EXAMPLES)
def test_sound_is_repeatable_stereo_without_clicks_at_the_ends(name):
    sound = sfx.EXAMPLES[name]()
    assert sound.dtype == np.float32 and sound.ndim == 2 and sound.shape[1] == 2
    assert np.abs(sound).max() == pytest.approx(0.5)
    assert np.abs(sound[[0, -1]]).max() < 0.01 and abs(sound.mean()) < 0.01
    assert np.array_equal(sound, sfx.EXAMPLES[name]())


@pytest.mark.skipif(not shutil.which("ffmpeg"), reason="Requires FFmpeg")
def test_saved_sound_loads_back_and_never_replaces_a_file(tmp_path):
    sound = sfx.impact(0.5)
    path = sfx.save(tmp_path / "work" / "hit.wav", sound, peak_db=-6)
    loaded = sfx.load(path)
    assert loaded.shape == sound.shape and np.abs(loaded - sound * 10 ** (-6 / 20) * 2).max() < 1e-3
    with pytest.raises(FileExistsError):
        sfx.save(path, sound)
