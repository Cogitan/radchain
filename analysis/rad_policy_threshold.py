"""Moved into the package in 1.5.0. This keeps the old command and import working:

    python analysis/rad_policy_threshold.py   is now   python -m radchain.analysis.rad_policy_threshold
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))

if __name__ == "__main__":
    import runpy
    runpy.run_module("radchain.analysis.rad_policy_threshold", run_name="__main__", alter_sys=True)
else:
    import importlib
    sys.modules[__name__] = importlib.import_module("radchain.analysis.rad_policy_threshold")
