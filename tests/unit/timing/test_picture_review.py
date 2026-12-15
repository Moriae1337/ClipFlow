from clipflow.application.editing.picture_review import clip_review, sample_review


def samples(*steps):
    return [dict(mean_luma_255=112, change_from_previous_sample_255=step) for step in (None, *steps)]


def test_review_distinguishes_cadence_from_a_cut_or_still():
    times = [0, 0.04, 0.08, 0.12]
    assert not sample_review(samples(0, 0, 0), times, adjacent=True)
    assert not sample_review(samples(0, 6, 0), times)
    assert not sample_review(samples(33, 45, 49), times)
    assert not sample_review(samples(0, 0, 6), times, adjacent=True)
    assert not sample_review(samples(0, 6, 0), times[::-1], adjacent=True)
    assert "cadence" in sample_review(samples(0, 6, 0), times, adjacent=True)["picture_review"]
    review = sample_review(samples(0, 90, 0), times, adjacent=True)["picture_review"]
    assert "cadence" not in review and review["change"]["seconds"] == times[1:3]


def test_dark_sample_uses_file_clock():
    rows = samples(9)
    rows[1]["mean_luma_255"] = 26
    tone = sample_review(rows, [12, 12.5])["picture_review"]["tone"]
    assert tone["seconds"] == 12.5 and "analyze_color" in tone["review"]
    rows[1].update(mean_luma_255=80, fraction_below_32=0.33)
    assert "tone" in sample_review(rows, [12, 12.5])["picture_review"]


def test_constant_speed_option_requires_an_unvoiced_unmapped_slow_clip():
    clip = dict(speed=0.7)
    assert clip_review(clip, 2, False)["constant_speed_option"] == dict(clip=2, speed=0.7, interpolation="rife")
    assert "constant_speed_option" not in clip_review(clip, 2, True)
    assert "constant_speed_option" not in clip_review(dict(speed=1), 2, False)
    mapped = dict(clip, time_map=True, interpolation="rife")
    assert "motion_review" in clip_review(mapped, 2, False)["timing"]
