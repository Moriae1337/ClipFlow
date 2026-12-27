# Effect performance

Keep linear effects in one stack to reduce transfers. Branches use CPU graph evaluation.

With OpenCL, check these GPU limits at delivery resolution.

- Box blur supports 32 px per axis and camera lens blur supports 12 px. Wider kernels use OpenCV.
- Pixel sorting supports lines up to 2,048 px. Check width for horizontal sorting and height for vertical sorting.

Time the full animated stack after warm-up. Changing parameters can rebuild sampling maps every frame. Check consecutive frames over the `1000 / fps` millisecond budget. Render static backgrounds once when possible.
