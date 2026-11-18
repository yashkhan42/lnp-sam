"""Measured verifier features behave as intended on shapes with a known answer."""

import json

import numpy as np
import pandas as pd
import pytest
from PIL import Image

from lnpsam.io import encode_rle
from lnpsam.verifier_features import FEATURES, build_feature_table, gradient_magnitude, image_scale, measure


def _scene(seed=0):
    rng = np.random.default_rng(seed)
    gray = 0.3 + 0.02 * rng.standard_normal((200, 300)).astype(np.float32)
    yy, xx = np.mgrid[:200, :300]
    disk = (yy - 60) ** 2 + (xx - 60) ** 2 <= 20 ** 2
    needle = (abs(yy - 150) <= 2) & (xx >= 40) & (xx <= 160)
    ring_outer = (yy - 60) ** 2 + (xx - 200) ** 2 <= 25 ** 2
    ring_hole = (yy - 60) ** 2 + (xx - 200) ** 2 <= 12 ** 2
    patch = (yy >= 120) & (yy < 180) & (xx >= 220) & (xx < 280)
    gray[disk | needle | (ring_outer & ~ring_hole)] = 0.8
    gray[ring_hole] = 0.35
    return gray, {"disk": disk, "needle": needle, "ring": ring_outer, "patch": patch}


def _context(gray, mask):
    grad = gradient_magnitude(gray)
    return grad, {"median_area": 800.0, "content_area": float(gray.size),
                  "grad_median": float(np.median(grad)), "grad_p90": float(np.percentile(grad, 90)),
                  "node": {"predicted_iou": 0.9, "stability_score": 0.9, "circularity": 0.8, "solidity": 0.9,
                           "edge_contrast": 0.5, "touches_border": False, "touches_exclusion": False}}


def _features(gray, mask, polarity=1.0):
    median, spread = image_scale(gray, [0, 0, gray.shape[1], gray.shape[0]])
    grad, context = _context(gray, mask)
    return measure(mask, mask, (gray - median) / spread, grad, polarity, context)


def test_particle_outlines_stand_out_and_background_does_not():
    gray, shapes = _scene()
    disk, patch = _features(gray, shapes["disk"]), _features(gray, shapes["patch"])
    assert disk["contrast"] > 5 and abs(patch["contrast"]) < 1
    assert disk["edge_mean"] > patch["edge_mean"] + 1
    assert disk["edge_strong_frac"] > 0.8 > patch["edge_strong_frac"]
    assert set(disk) == set(FEATURES)
    assert all(np.isfinite(v) for v in disk.values())


def test_tem_polarity_makes_dark_particles_positive():
    gray, shapes = _scene()
    tem = 1.0 - gray                      # dark particles on a light background
    assert _features(tem, shapes["disk"], polarity=-1.0)["contrast"] == pytest.approx(
        _features(gray, shapes["disk"])["contrast"], rel=1e-3)


def test_needles_are_measured_at_needle_scale():
    gray, shapes = _scene()
    needle, disk = _features(gray, shapes["needle"]), _features(gray, shapes["disk"])
    assert needle["log_aspect"] > 2.5 and disk["log_aspect"] < 0.2
    assert needle["thickness_rel"] < 0.3 < 0.8 < disk["thickness_rel"]
    assert needle["contrast"] > 5         # the ring follows the needle's width, not its length


def test_hollow_rings_show_a_dark_core():
    gray, shapes = _scene()
    assert _features(gray, shapes["ring"])["core_minus_rim"] < -3
    assert abs(_features(gray, shapes["disk"])["core_minus_rim"]) < 1


def test_feature_table_keeps_rules_out_of_the_features(tmp_path):
    gray, shapes = _scene()
    panel = "lab20260602_alkT9__img01"
    (tmp_path / "data").mkdir()
    (tmp_path / "img").mkdir()
    Image.fromarray((gray * 255).astype(np.uint8)).save(tmp_path / "img/a.png")
    pd.DataFrame([{"panel_id": panel, "paper_id": "lab20260602_alkT9", "image_path": "img/a.png",
                   "modality": "SEM", "nm_per_px": ""}]).to_csv(tmp_path / "data/manifest_lab_sem.csv", index=False)
    run = tmp_path / "runs/lab_sem_v1" / panel
    for sub in ("proposals", "resolve", "measure", "cleanup"):
        (run / sub).mkdir(parents=True)
    nodes = []
    for node_id, name in enumerate(["disk", "needle", "patch"]):
        mask = shapes[name]
        nodes.append({"node_id": node_id, "rle": encode_rle(mask), "filled_rle": encode_rle(mask),
                      "predicted_iou": 0.9, "stability_score": 0.95, "circularity": 0.5, "solidity": 0.9,
                      "edge_contrast": 0.3, "touches_border": False, "touches_exclusion": False,
                      "area": int(mask.sum()), "excl_overlap": 0.0, "sam_annotation_id": node_id})
    pd.DataFrame(nodes).to_parquet(run / "proposals" / f"{panel}__nodes.parquet")
    pd.DataFrame({"node_id": [0, 1, 2], "role": ["particle", "rejected", "bg_patch"]}).to_csv(
        run / "resolve" / f"{panel}__roles.csv", index=False)
    pd.DataFrame({"particle_id": [0]}).to_csv(run / "measure" / f"{panel}__particles.csv", index=False)
    (run / "cleanup" / f"{panel}.json").write_text(json.dumps({"content_box": [0, 0, 300, 200], "modality": "SEM"}))
    folder = tmp_path / "runs/review"
    folder.mkdir()
    cands = [{"candidate_id": f"{panel}:k:{i}", "panel_id": panel, "node_id": i, "split": "train",
              "field_group": "alkT9_01", "source_image": "img/a.png",
              "proposal_file": f"runs/lab_sem_v1/{panel}/proposals/{panel}__nodes.parquet"} for i in range(3)]
    (folder / "manifest.json").write_text(json.dumps({"candidates": cands}))
    pd.DataFrame([{"candidate_id": cands[0]["candidate_id"], "decision": "particle_good", "tags": "compact"},
                  {"candidate_id": cands[1]["candidate_id"], "decision": "particle_good", "tags": "needle"},
                  {"candidate_id": cands[2]["candidate_id"], "decision": "background", "tags": ""}]).to_csv(
        folder / "labels.csv", index=False)
    table = build_feature_table(tmp_path, folders=(("runs/review", "lab"),))
    assert table.label.tolist() == [1, 1, 0]
    assert table.rules_reported_particle.tolist() == [1, 0, 0]
    assert table.rules_role.tolist() == ["particle", "rejected", "bg_patch"]
    assert not {"rules_role", "rules_reported_particle", "decision", "label"} & set(FEATURES)
    assert table[list(FEATURES)].notna().all().all()


def test_excluded_images_are_left_out(tmp_path):
    import json
    import pandas as pd
    from lnpsam.verifier_features import load_candidates

    folder = tmp_path / "runs/f"
    folder.mkdir(parents=True)
    cands = [{"candidate_id": f"{p}:k:1", "panel_id": p, "node_id": 1} for p in ("good__img01", "bad__img06")]
    (folder / "manifest.json").write_text(json.dumps({"candidates": cands}))
    (tmp_path / "data").mkdir()
    pd.DataFrame({"panel_id": ["bad__img06"], "reason": ["blurred"]}).to_csv(tmp_path / "data/excluded_panels.csv", index=False)
    assert load_candidates(tmp_path, (("runs/f", "lab"),))["panel_id"].tolist() == ["good__img01"]
