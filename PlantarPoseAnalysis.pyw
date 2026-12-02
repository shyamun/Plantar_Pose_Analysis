"""Plantar Pose Analysis - windowless launcher (no console). The Desktop shortcut points here."""
import multiprocessing
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from main import main  # noqa: E402

# The processing pool (core/parallel.py) starts worker processes that re-import this file.
# Everything that opens the app must stay behind this guard, or every worker would open a window.
if __name__ == "__main__":
    multiprocessing.freeze_support()
    sys.exit(main())
