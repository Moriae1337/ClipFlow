# Measuring frame latency

At 30 fps the entire frame has about 33 ms. Time the full stack with changing input and the intended animation. Report the median, slowest frames and consecutive budget misses. Separate warm-up, decoding and encoding from renderer costs.

In a 1080p test on an RTX 3050 Ti Laptop GPU, six fixed stacks exceeded 33 ms on 6 of 10,800 frames. Animating those stacks raised that count to 8,912. The test included sampling, packing and readback, excluded video I/O and skipped five warm-up frames per case.

Repeat on the target machine. Check whether a static background can be rendered once before optimizing individual filters.
