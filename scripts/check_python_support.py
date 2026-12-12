"""Run offline contract checks with explicitly supplied installed interpreters."""

import argparse
import os
from pathlib import Path
import subprocess
import sys


TESTS = (
    "tests/contracts/test_lightweight_contracts.py",
    "tests/contracts/test_feature_architecture.py",
    "tests/contracts/test_schemas.py",
    "tests/integration/catalog/test_catalog_only.py",
)


def main():
    """Check each interpreter; environments must already contain project dependencies."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--python", action="append", dest="interpreters",
                        help="Installed Python executable; repeat for minimum and primary runtimes")
    arguments = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    for index, interpreter in enumerate(arguments.interpreters or [sys.executable]):
        subprocess.run([interpreter, "-c", "import sys; assert sys.version_info >= (3,9); print(sys.version)"],
                       cwd=root, check=True)
        temporary = root / ".pytest_cache" / f"python-support-temp-{index}"
        temporary.mkdir(parents=True, exist_ok=True)
        environment = dict(os.environ, TMP=str(temporary), TEMP=str(temporary))
        subprocess.run([interpreter, "-m", "pytest", "-q", "--capture=sys", *TESTS,
                        "--basetemp", str(root / ".pytest_cache" / f"python-support-{index}")],
                       cwd=root, env=environment, check=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
