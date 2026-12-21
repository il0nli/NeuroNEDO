"""Run any repo script on the OpenCL backend: python compat/run.py experiments/expNN_*.py [args...]

Puts compat/, src/ and the repo root on sys.path, then runs the script unmodified. On Windows it also asks the
system not to sleep while this process is alive (the request ends with the process).
"""

import ctypes
import os
import runpy
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))

if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    for s in (sys.stdout, sys.stderr):
        s.reconfigure(encoding="utf-8", line_buffering=True)
    if sys.platform == "win32":
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000000 | 0x00000001)  # ES_CONTINUOUS | ES_SYSTEM_REQUIRED
    sys.path[0:1] = [os.path.join(ROOT, "compat"), os.path.join(ROOT, "src"), ROOT]
    sys.argv = sys.argv[1:]
    runpy.run_path(sys.argv[0], run_name="__main__")
