"""Three-class verifier decision: cluster first, then the frozen particle cutoff and veto."""

import numpy as np

from lnpsam.verifier_train3 import decide


def test_decision_order_cluster_then_particle_cutoff_then_veto():
    proba = np.array([
        [0.30, 0.40, 0.30],   # cluster is the largest -> cluster
        [0.50, 0.20, 0.30],   # particle share 0.625 -> particle
        [0.30, 0.20, 0.50],   # particle share 0.375 -> background
        [0.60, 0.10, 0.30],   # particle, but the rules called it a gap -> background
        [0.40, 0.45, 0.15],   # cluster beats particle even with a high particle share
    ])
    roles = ["particle", "particle", "spot", "gap", "particle"]
    assert decide(proba, roles).tolist() == [1, 0, 2, 2, 1]
    assert decide(proba, roles, veto=()).tolist() == [1, 0, 2, 0, 1]
