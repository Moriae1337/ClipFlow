import numpy as np

from clipflow.application.editing.false_descriptions import false_descriptions


class Encoder:
    """Texts about water point one way, everything else the other."""

    def encode(self, texts):
        return np.array([[1.0, 0.0] if "water" in t else [0.0, 1.0] for t in texts])


def report(parts, pool):
    return dict(retrieval_pool=[dict(shot_id=s, description_key=[s, "r", "e"], description=dict(subject=d))
                                for s, d in pool.items()], parts=parts)


def part(query, *candidates):
    return dict(visual_query=query, candidates=[dict(shot_id=s, verdict=v, reason=r) for s, v, r in candidates])


POOL = {"false": "Giorno in profile", "honest": "head in pink water", "once": "Giorno smiling", "kept": "Giorno walks"}


def test_a_shot_rejected_twice_with_reasons_unlike_its_description_is_named():
    reports = [report([
        part("riverbank Giorno", ("false", "rejected", "Shows a head in pink water"),
             ("honest", "rejected", "Shows a head in water, no riverbank"),
             ("once", "rejected", "Shows water"), ("kept", "rejected", "Shows water")),
        part("Trish looking down", ("false", "rejected", "Shows a head in water"),
             ("honest", "rejected", "Pink water, no woman"), ("kept", "confirmed", "")),
    ], POOL)]
    # honest: its description matches what the checks saw; once: one need only; kept: confirmed elsewhere.
    assert false_descriptions(reports, Encoder()) == [["false", "r", "e"]]


def test_no_rejections_need_no_encoder():
    assert false_descriptions([report([part("q", ("kept", "confirmed", ""))], POOL)], encoder=None) == []
