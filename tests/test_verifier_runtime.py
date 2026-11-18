"""Runtime verifier: features match training, the call follows the frozen rule, Step 4 uses it."""

import numpy as np
import pandas as pd
import pytest

from lnpsam import graph, proposals, resolve
from lnpsam.verifier import Verifier, decide, measured_features, verifier_inputs
from lnpsam.verifier_embed import GRID, INPUT, embed_masks, embed_outlines
from lnpsam.verifier_features import FEATURES
from toys import BG, CFG, PARTICLE, SHAPE
from toys import disk_mask as _disk


def fake_network(batch):
    n = batch.shape[0]
    tiles = batch[:, 0].reshape(n, GRID, INPUT // GRID, GRID, INPUT // GRID).mean(axis=(2, 4))
    patches = np.repeat(tiles.reshape(n, GRID * GRID, 1), 3, axis=2)
    return patches.mean(1), patches


def test_decision_cluster_first_then_cutoff_and_veto():
    p_v2 = np.array([0.9, 0.9, 0.3, 0.9])
    p_v3 = np.array([[0.2, 0.6, 0.2], [0.7, 0.1, 0.2], [0.7, 0.1, 0.2], [0.7, 0.1, 0.2]])
    roles = ["particle", "particle", "particle", "rejected"]
    assert decide(p_v2, p_v3, roles, 0.45, ("gap", "rejected")).tolist() == [
        "cluster", "particle", "background", "background"]
    # the veto blocks a cluster call too
    assert decide(p_v2[:1], p_v3[:1], ["gap"], 0.45, ("gap", "rejected")).tolist() == ["background"]


def _panel():
    gray = np.full(SHAPE, BG, dtype=np.float32)
    masks = [_disk((50, 50), 15), _disk((50, 120), 10), _disk((140, 90), 30)]
    for m in masks[:2]:
        gray[m] = PARTICLE
    gray += np.random.default_rng(0).normal(0, 0.02, SHAPE).astype(np.float32)
    annotations = [{"segmentation": m, "predicted_iou": 0.9, "stability_score": 0.9, "point_coords": [[0.0, 0.0]]}
                   for m in masks]
    content_mask = np.ones(SHAPE, dtype=bool)
    nodes = proposals.postprocess_proposals(
        annotations, gray, exclusion=np.zeros(SHAPE, dtype=bool), content_mask=content_mask,
        content_box=(0, 0, SHAPE[1], SHAPE[0]), crop_offset=(0, 0), sam_config=CFG["sam"])
    return gray, content_mask, graph.run_graph(nodes, CFG)


def test_runtime_embedding_matches_the_training_embedding(tmp_path):
    """embed_masks (pipeline) and embed_outlines (training) give the same vectors for the same outline."""
    import json
    from PIL import Image
    from lnpsam.io import encode_rle

    gray, _, g = _panel()
    reps, _ = verifier_inputs(g)
    v_in, v_out, v_cls = embed_masks(gray, [n["mask"] for n in reps], (0, 0, SHAPE[1], SHAPE[0]), fake_network, 2)
    # the same outlines through the training path
    panel = "lab20260602_alkT9__img01"
    (tmp_path / "img").mkdir()
    Image.fromarray((np.clip(gray, 0, 1) * 255).astype(np.uint8)).save(tmp_path / "img/a.png")
    from lnpsam.io import load_image
    gray8, _ = load_image(tmp_path / "img/a.png")
    v_in8, _, _ = embed_masks(gray8, [n["mask"] for n in reps], (0, 0, SHAPE[1], SHAPE[0]), fake_network, 2)
    run = tmp_path / "runs/r" / panel
    (run / "proposals").mkdir(parents=True)
    (run / "cleanup").mkdir()
    pd.DataFrame([{"node_id": n["node_id"], "rle": encode_rle(n["mask"]), "filled_rle": encode_rle(n["filled"])}
                  for n in reps]).to_parquet(run / "proposals" / f"{panel}__nodes.parquet")
    (run / "cleanup" / f"{panel}.json").write_text(json.dumps({"content_box": [0, 0, SHAPE[1], SHAPE[0]]}))
    (tmp_path / "f").mkdir()
    (tmp_path / "f" / "manifest.json").write_text(json.dumps({"candidates": [
        {"candidate_id": f"{panel}:k:{n['node_id']}", "panel_id": panel, "node_id": n["node_id"], "split": "train",
         "field_group": "g", "source_image": "img/a.png",
         "proposal_file": f"runs/r/{panel}/proposals/{panel}__nodes.parquet"} for n in reps]}))
    table = embed_outlines(tmp_path, fake_network, folders=(("f", "lab"),), batch_size=3, log=lambda *_: None)
    assert np.allclose(table[[c for c in table.columns if c.startswith("in_")]].to_numpy(), v_in8)
    assert v_in.shape == (len(reps), 3) and np.isfinite(v_out).all() and np.isfinite(v_cls).all()


def test_measured_features_have_the_training_columns():
    gray, _, g = _panel()
    reps, real = verifier_inputs(g)
    table = measured_features(reps, real, gray, (0, 0, SHAPE[1], SHAPE[0]), "TEM")
    assert list(table.columns) == ["node_id", *FEATURES] and len(table) == len(reps)
    assert table[list(FEATURES)].notna().all().all()


class _Fixed:
    """Stand-in classifier returning fixed probabilities per row."""

    def __init__(self, proba):
        self.proba = np.asarray(proba)

    def predict_proba(self, X):
        return self.proba[: len(X)]


def test_score_and_resolve_with_stand_in_models():
    gray, content_mask, g = _panel()
    reps, real = verifier_inputs(g)
    n = len(reps)
    # outline 0 particle, 1 cluster, 2 background (by v2 probability)
    v2 = {"A": _Fixed([[0.1, 0.9], [0.1, 0.9], [0.9, 0.1]]), "B": _Fixed([[0.1, 0.9], [0.1, 0.9], [0.9, 0.1]]),
          "measured": list(FEATURES[:5]), "dino": ["in_000", "out_000"]}
    v3 = {"A": _Fixed([[0.8, 0.1, 0.1], [0.1, 0.8, 0.1], [0.1, 0.1, 0.8]]),
          "B": _Fixed([[0.8, 0.1, 0.1], [0.1, 0.8, 0.1], [0.1, 0.1, 0.8]]),
          "measured": list(FEATURES[:5]), "dino": ["cls_000"]}
    verifier = Verifier(v2, v3, cutoff=0.45, veto=("gap", "rejected"), embed=fake_network)
    rules = resolve.run_resolve(g, gray, content_mask, "TEM", None, CFG)
    scores = verifier.score(reps, real, gray, (0, 0, SHAPE[1], SHAPE[0]), "TEM",
                            {x["node_id"]: x["role"] for x in rules.nodes})
    assert n == 3 and scores["v_call"].tolist() == ["particle", "cluster", "background"]
    resolved = resolve.run_resolve(g, gray, content_mask, "TEM", None, CFG,
                                   verdicts=dict(zip(scores["node_id"], scores["v_call"])))
    roles = {x["node_id"]: x["role"] for x in resolved.nodes}
    ids = scores["node_id"].tolist()
    assert [roles[i] for i in ids] == ["particle", "aggregate", "background"]
