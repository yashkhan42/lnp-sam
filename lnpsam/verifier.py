"""Step 4 verifier (v5): a learned particle / cluster / background call for every outline.

Used by ``lnpsam.run`` when ``verifier.enabled`` is true (or ``--verifier`` is given):

1. Step 4 runs with the rules as before; its roles are kept for the veto and for review.
2. Every representative outline is measured (:func:`lnpsam.verifier_features.measure`)
   and described by the frozen DINOv2 ViT-S/14 (:func:`lnpsam.verifier_embed.embed_masks`),
   exactly as for training.
3. The call: ``background`` when the rules called the outline gap or rejected (the veto);
   otherwise ``cluster`` when classifier v3 finds cluster the most likely class; otherwise
   ``particle`` when classifier v2's probability is at least the frozen cutoff; otherwise
   ``background``. Cutoff and veto are
   read from ``<models_v2>/cutoff.json``, frozen on validation.
4. Step 4 runs again with the calls (:func:`lnpsam.resolve.run_resolve`, ``verdicts``).
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from .verifier_embed import embed_masks
from .verifier_features import FEATURES, gradient_magnitude, image_scale, measure

CALLS = ("particle", "cluster", "background")


def decide(p_v2, p_v3, rules_role, cutoff, veto):
    """The call per outline: background when vetoed; else cluster (v3), then particle (v2 cutoff), else background.

    The veto (rules role gap or rejected) blocks both the particle and the cluster call.
    """
    p_v3 = np.asarray(p_v3)
    vetoed = np.isin(np.asarray(rules_role, dtype=object), list(veto))
    cluster = (p_v3.argmax(1) == 1) & ~vetoed
    particle = (np.asarray(p_v2) >= cutoff) & ~vetoed
    return np.where(cluster, "cluster", np.where(particle, "particle", "background"))


def measured_features(reps, all_nodes, gray, content_box, modality):
    """One row of measured features per representative outline (as in verifier_features)."""
    median, spread = image_scale(gray, content_box)
    z = (gray - median) / spread
    grad = gradient_magnitude(gray)
    x0, y0, x1, y1 = content_box
    g_content = grad[y0:y1, x0:x1]
    polarity = -1.0 if str(modality).upper() == "TEM" else 1.0
    context = {
        "median_area": float(np.median([n["area"] for n in all_nodes])),  # every Step-2 mask, as in training
        "content_area": float((x1 - x0) * (y1 - y0)),
        "grad_median": float(np.median(g_content)),
        "grad_p90": float(np.percentile(g_content, 90)),
    }
    rows = []
    for n in reps:
        mask, filled = np.asarray(n["mask"], bool), np.asarray(n["filled"], bool)
        rows.append({"node_id": n["node_id"], **measure(mask, filled, z, grad, polarity, dict(context, node=n))})
    return pd.DataFrame(rows, columns=["node_id", *FEATURES])


def dino_features(reps, gray, content_box, run, batch_size=32):
    v_in, v_out, v_cls = embed_masks(gray, [np.asarray(n["mask"], bool) for n in reps], content_box, run, batch_size)
    columns = {}
    for kind, block in (("in", v_in), ("out", v_out), ("cls", v_cls)):
        for i in range(block.shape[1]):
            columns[f"{kind}_{i:03d}"] = block[:, i]
    return pd.DataFrame({"node_id": [n["node_id"] for n in reps], **columns})


class Verifier:
    """Frozen classifiers v2 (particle vs background) and v3 (particle / cluster / background)."""

    def __init__(self, models_v2, models_v3, cutoff, veto, embed, batch_size=32):
        self.models_v2, self.models_v3 = models_v2, models_v3
        self.cutoff, self.veto = float(cutoff), tuple(veto)
        self.embed = embed            # batch (N, 3, 224, 224) -> (cls (N, D), patches (N, 256, D))
        self.batch_size = batch_size

    @classmethod
    def from_config(cls, vcfg, embed=None):
        import joblib

        v2, v3 = Path(vcfg["models_v2"]), Path(vcfg["models_v3"])
        decision = json.loads((v2 / "cutoff.json").read_text())
        if embed is None:
            from .verifier_embed import MODEL, load_model

            embed = load_model(vcfg.get("dino_model", MODEL), vcfg.get("device", "cpu"))
        return cls(joblib.load(v2 / "models.joblib"), joblib.load(v3 / "models.joblib"),
                   decision["cutoff"], decision.get("veto_roles", []), embed, int(vcfg.get("batch_size", 32)))

    def score(self, reps, all_nodes, gray, content_box, modality, rules_roles):
        """Per representative outline: probabilities, the rules' role and the call.

        ``reps`` are the representative, non-virtual Step-3 nodes; ``all_nodes`` every Step-2
        mask of the panel; ``rules_roles`` maps node id -> role from the rules-only Step 4.
        """
        from .verifier_train import predict
        from .verifier_train3 import predict3

        columns = ["node_id", "v_rules_role", "v_p_particle", "v_p3_particle", "v_p3_cluster", "v_p3_background",
                   "v_call"]
        if not reps:
            return pd.DataFrame(columns=columns)
        table = measured_features(reps, all_nodes, gray, content_box, modality).merge(
            dino_features(reps, gray, content_box, self.embed, self.batch_size), on="node_id", validate="1:1")
        p_v2 = predict(self.models_v2, table)["C"]
        p_v3 = predict3(self.models_v3, table)
        roles = table["node_id"].map(rules_roles).fillna("").to_numpy(dtype=object)
        return pd.DataFrame({
            "node_id": table["node_id"].to_numpy(), "v_rules_role": roles, "v_p_particle": p_v2,
            "v_p3_particle": p_v3[:, 0], "v_p3_cluster": p_v3[:, 1], "v_p3_background": p_v3[:, 2],
            "v_call": decide(p_v2, p_v3, roles, self.cutoff, self.veto),
        }, columns=columns)


def verifier_inputs(graph_result):
    """Representative, non-virtual Step-3 nodes (what the verifier scores) and every Step-2 mask."""
    real = [n for n in graph_result.nodes if not n.get("virtual", False)]
    return [n for n in real if n["is_representative"]], real
