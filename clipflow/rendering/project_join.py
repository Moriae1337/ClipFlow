"""Bound the number of simultaneous decoders during project assembly."""

from contextlib import contextmanager
from fractions import Fraction
from pathlib import Path
from tempfile import TemporaryDirectory


def tagged_bt709(paths) -> bool:
    """Check for consistently tagged, limited-range BT.709 YUV sources."""
    import av

    unique = set(paths)
    for path in unique:
        with av.open(str(path)) as media:
            video = media.streams.video[0]
            # FFmpeg assigns value 1 to BT.709 in all three enums and to MPEG range.
            if video.pix_fmt != "yuv420p" or (
                video.colorspace, video.color_primaries, video.color_trc, video.color_range
            ) != (1, 1, 1, 1):
                return False
    return bool(unique)


@contextmanager
def project_inputs(folder: Path, pieces: list[Path], fps: int):
    """Yield picture inputs in timeline order, releasing scratch video on exit.

    Large concat graphs allocate a decoder and frame queues for every shot.
    Spool their decoded samples losslessly with one decoder open at a time.
    The project applies audio, grading, layers and range trims afterwards.
    """
    if len(pieces) <= 8:
        yield pieces
        return

    import av

    with TemporaryDirectory(dir=folder) as tmp:
        path = Path(tmp) / "joined.nut"
        with av.open(str(path), "w") as output:
            stream = output.add_stream("ffv1", rate=fps)
            stream.thread_count = 4
            clock = Fraction(1, fps)
            count = 0
            for piece in pieces:
                before = count
                with av.open(str(piece)) as source:
                    video = source.streams.video[0]
                    video.thread_count = 2
                    for frame in source.decode(video):
                        if count == 0:
                            stream.width, stream.height = frame.width, frame.height
                            stream.pix_fmt = frame.format.name
                            stream.codec_context.sample_aspect_ratio = video.sample_aspect_ratio or Fraction(1)
                            stream.codec_context.colorspace = frame.colorspace
                            stream.codec_context.color_range = frame.color_range
                        if (frame.width, frame.height, frame.format.name) != (
                            stream.width, stream.height, stream.pix_fmt
                        ):
                            raise ValueError(f"Inconsistent project picture format in {piece.name}")
                        frame.pts, frame.time_base = count, clock
                        output.mux(stream.encode(frame))
                        count += 1
                if count == before:
                    raise ValueError(f"Empty project picture in {piece.name}")
            output.mux(stream.encode())
        yield [path]
