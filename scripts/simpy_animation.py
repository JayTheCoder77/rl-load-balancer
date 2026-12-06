"""Minimal, instant-loading SimPy + A2C live Tkinter visualization."""
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from visualization.live_dashboard import main


if __name__ == "__main__":
    main()
