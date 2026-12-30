"""ClipFlow — Video editing tools for agents."""

import os

# NumPy and SciPy each reserve about 30 MB per math thread, 1 GB per process on 16 cores, although four threads are
# as fast here. With several processes open Windows then refuses memory. The value is read when NumPy loads.
os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")

__version__ = "0.0.2"
