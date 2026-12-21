"""Step 5: Recover orphans -- deferred (not implemented).

Prompting SAM with a box around an orphan cavity can only capture the whole
particle when the cavity is at least ~1/2.2 of the particle's diameter (the
largest ``recover.box_scales``). In-scope hollow particles have small central
openings (12-36 % of the diameter), and the development panels contained no
orphans; the only near-miss was a gap. The fallback for unrecovered orphans
runs in Step 6 (:func:`lnpsam.measure.apply_orphan_fallback`).
"""

from __future__ import annotations


def run_recover(*args, **kwargs):
    raise NotImplementedError(
        "Step 5 (Recover) is deferred (not implemented); unrecovered orphans "
        "are handled by the orphan fallback in Step 6 (lnpsam.measure)."
    )
