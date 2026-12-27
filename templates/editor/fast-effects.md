# Choosing an effect path

Keep a linear chain in one stack to reduce transfers. Branches use CPU graph evaluation. OpenCL availability, resolution and sampled settings all affect the execution path.

- GPU limits include 32 px per axis for box blur and 12 px for camera lens blur. Wider kernels use OpenCV.
- Pixel sorting uses the GPU for lines up to 2,048 pixels. Check width for horizontal lines and height for vertical lines.
- Changing generator parameters can rebuild sampling maps on every frame. Measure a moving passage before committing to an animated background.

Compare the actual output at delivery resolution, including transparent edges. Measure cold start separately from steady playback.
