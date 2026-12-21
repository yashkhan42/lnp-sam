"""LNP-SAM: calibrated lignin-nanoparticle sizing from micrograph panels.

The pipeline has six steps: cleanup -> proposals -> graph -> resolve -> recover -> measure.
Step 5 (recover) is deferred; its orphan fallback runs in measure.
"""

__version__ = "0.1.0"
