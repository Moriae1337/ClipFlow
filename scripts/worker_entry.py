"""Entry point for the packaged Windows worker."""

import multiprocessing
import os
import sys
from pathlib import Path


if __name__ == "__main__":
    multiprocessing.freeze_support()
    if getattr(sys, "frozen", False):
        bundle = Path(sys._MEIPASS)
        os.environ["PATH"] = str(bundle) + os.pathsep + os.environ.get("PATH", "")
    from clipflow.interfaces.cli import main

    sys.exit(main())
