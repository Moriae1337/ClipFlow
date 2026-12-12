"""Stream packed video frames to a private FFmpeg input."""

from typing import BinaryIO, Iterable

from clipflow.rendering.frame_decoder import DecodedFrame


def write_frames(
    stream: BinaryIO,
    frames: Iterable[DecodedFrame],
    width: int,
    height: int,
) -> int:
    """Write packed YUV420P frames to FFmpeg."""
    count = 0

    for item in frames:
        frame = item.frame

        if (frame.width, frame.height) != (width, height):
            raise ValueError("Unexpected frame dimensions.")

        pixels = frame.to_ndarray(format="yuv420p")
        data = pixels.tobytes()

        if stream.write(data) != len(data):
            raise RuntimeError("Incomplete frame write.")

        count += 1

    return count


def raw_video_input(
    width: int,
    height: int,
    fps: int,
) -> list[str]:
    """Build FFmpeg arguments for raw video input."""
    if min(width, height, fps) <= 0 or width % 2 or height % 2:
        raise ValueError("Invalid YUV420P video parameters.")

    return [
        "-f",
        "rawvideo",
        "-pixel_format",
        "yuv420p",
        "-video_size",
        f"{width}x{height}",
        "-framerate",
        str(fps),
        "-i",
        "pipe:0",
    ]
