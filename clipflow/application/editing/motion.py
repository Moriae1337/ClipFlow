"""Optional change measurements from the same decode as repeated-frame inspection."""


def inspect_motion_window(path: str, start: float, end: float, *, include_repeats: bool = False) -> dict:
    """Estimate distinct pictures per second and visual phases on the source clock."""
    import cv2

    from clipflow.scenes import inspect_repeated_frames

    previous = None
    changes = []

    def observe(timestamp, thumb):
        nonlocal previous
        if previous is not None:
            changes.append((timestamp, float(cv2.absdiff(previous, thumb).mean())))
        previous = thumb

    report = inspect_repeated_frames(path, start, end - min(1e-6, (end - start) / 2), observe=observe)
    distinct = report["frames_checked"] - report["candidate_repeats"]
    peaks = []
    for i in sorted(range(len(changes)), key=lambda j: -changes[j][1]):
        t, value = changes[i]
        if value <= 0.5 or any(abs(t - peak["source_event"]) < 0.25 for peak in peaks):
            continue
        a = b = i
        while a and changes[a - 1][1] >= value / 2:
            a -= 1
        while b + 1 < len(changes) and changes[b + 1][1] >= value / 2:
            b += 1
        peaks.append(dict(source_event=round(t, 6), change=round(value, 2),
                          phase=[round(changes[a][0], 6), round(changes[b][0], 6)]))
        if len(peaks) == 5:
            break
    return dict(**({"repeated_frames": report} if include_repeats else {}),
                estimated_unique_fps=round(distinct / (end - start), 2),
                repeats=report["candidate_repeats"], peaks=peaks,
                note="Visual changes can include cuts or flashes. Verify the action in frames.")
