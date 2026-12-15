"""Select original frames for forward time remapping."""

from contextlib import closing
from typing import Iterator, Optional

from clipflow.contracts.time_map import TimeMap, reaches_frame
from clipflow.rendering.frame_decoder import DecodedFrame, decode_frames
from clipflow.rendering.interpolation import InterpolationSession
from clipflow.rendering.source_clock import SourceVideoClock


def select_mapped_frames(
    path: str,
    time_map: TimeMap,
    frame_count: int,
    clock: SourceVideoClock,
    *,
    interpolation: str = "off",
    session: Optional[InterpolationSession] = None,
) -> Iterator[DecodedFrame]:
    """Stream source frames selected by a forward time map."""
    targets = time_map.sample_frames(frame_count)
    if interpolation != "off" and session is None:
        session = InterpolationSession()

    with closing(
        decode_frames(
            path,
            time_map.keyframes[0].source,
            time_map.keyframes[-1].source,
            clock,
        )
    ) as frames:
        current = next(frames, None)
        if current is None:
            raise ValueError("No source frames available.")

        following = next(frames, None)

        for target in targets:
            while (
                following is not None
                and following.timestamp < time_map.keyframes[-1].source
                and reaches_frame(target, following.timestamp)
            ):
                current = following
                following = next(frames, None)

            if session is None:
                yield current
            else:
                yield session.select(
                    interpolation,
                    current,
                    following,
                    target,
                    time_map.keyframes[0].source,
                    time_map.keyframes[-1].source,
                )
