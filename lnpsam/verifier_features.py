"""Measured features for the particle/background verifier (step 1 of the classifier).

    python -m lnpsam.verifier_features --out runs/verifier_features_v1

One row per labeled SAM outline from the review folders. Features are measurements of the
outline and the image around it; Step 4's roles and rules are never used as features. The
Step 4 decision for each outline is kept in separate ``rules_*`` columns, only so the
classifier can later be compared with the current rules on the same outlines.

Brightness is measured on each image's own scale (median and spread of its content area) and
signed by modality, so "brighter than its surroundings" in SEM and "darker than its
surroundings" in TEM both come out positive. Ring and core widths follow each outline's own
thickness (its largest inscribed radius), so a needle is measured at needle scale rather than
at the scale of its length.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import ndimage

from .io import decode_rle, load_image

FOLDERS = (
    ("runs/verifier_annotation_v1", "lab"),
    ("runs/verifier_annotation_lit_v1", "literature"),
    ("runs/verifier_annotation_lit_hollow_v1", "literature"),
    ("runs/verifier_annotation_needle_v1", "lab"),
    ("runs/verifier_annotation_hard_v1", "lab"),       # hard examples: training only, not a random sample
    ("runs/verifier_annotation_cluster_v1", "lab"),    # cluster top-up: training only, not a random sample
)
MANIFESTS = ("data/manifest_lab_sem.csv", "data/manifest_lit_train.csv", "data/manifest_lab_shapes.csv")
POSITIVE = {"particle_good", "particle_poor"}
NEGATIVE = {"background"}
# Step 2 measurements reused as they are. "quality" and "bg_candidate" are left out: they are
# Step 2's own heuristic combinations, i.e. rules rather than measurements.
NODE_FEATURES = ("predicted_iou", "stability_score", "circularity", "solidity", "edge_contrast")
FEATURES = (
    "sam_pred_iou", "sam_stability", "log_area_px", "log_area_rel", "log_area_frac",
    "circularity", "solidity", "log_aspect", "extent", "thickness_rel", "has_holes", "hole_frac",
    "touches_border", "touches_exclusion",
    "mean_in", "std_in", "p10_in", "p90_in", "mean_ring", "std_ring",
    "contrast", "contrast_abs", "contrast_snr", "core_minus_rim",
    "edge_mean", "edge_strong_frac", "edge_vs_ring", "grad_in", "step2_edge_contrast",
)


def image_scale(gray, content_box):
    """Median and robust spread of the content area, the unit for every brightness feature."""
    x0, y0, x1, y1 = content_box
    region = gray[y0:y1, x0:x1]
    median = float(np.median(region))
    spread = 1.4826 * float(np.median(np.abs(region - median)))
    if spread < 1e-3:
        spread = max(float(region.std()), 1e-3)
    return median, spread


def gradient_magnitude(gray):
    smooth = ndimage.gaussian_filter(gray.astype(np.float32), 1.0)
    return np.hypot(ndimage.sobel(smooth, 1), ndimage.sobel(smooth, 0))


def _crop(mask, pad):
    ys, xs = np.nonzero(mask)
    y0, y1 = max(0, ys.min() - pad), min(mask.shape[0], ys.max() + 1 + pad)
    x0, x1 = max(0, xs.min() - pad), min(mask.shape[1], xs.max() + 1 + pad)
    return slice(y0, y1), slice(x0, x1)


def measure(mask, filled, z, grad, polarity, context):
    """Features for one outline.

    ``mask``/``filled``: the SAM mask and its hole-filled footprint (bool, full image).
    ``z``: the image in its own units, ``(gray - median) / spread``.
    ``grad``: gradient magnitude of the image (in gray units). ``polarity``: +1 SEM, -1 TEM.
    ``context``: per-image numbers (``median_area``, ``content_area``, ``grad_median``,
    ``grad_p90``, ``spread``) and the outline's Step 2 row (``node``).
    """
    node = context["node"]
    area = int(mask.sum())
    farea = int(filled.sum())
    radius_guess = max(2, int(math.sqrt(farea / math.pi)))
    sy, sx = _crop(filled, pad=radius_guess + 20)
    m, f, zc, gc = mask[sy, sx], filled[sy, sx], z[sy, sx], grad[sy, sx]

    inside = ndimage.distance_transform_edt(f)
    thickness = float(inside.max())                     # largest inscribed radius
    ring_w = int(np.clip(round(thickness), 2, 15))
    ring = ndimage.binary_dilation(f, iterations=ring_w) & ~f
    boundary = f & ~ndimage.binary_erosion(f)
    core = inside > max(1.0, thickness / 2)
    rim = f & ~core

    ys, xs = np.nonzero(f)
    cov = np.cov(np.vstack([xs, ys])) if len(xs) > 2 else np.eye(2)
    eig = np.sort(np.clip(np.linalg.eigvalsh(cov), 1e-6, None))
    bbox_area = (np.ptp(ys) + 1) * (np.ptp(xs) + 1)

    z_in, z_ring = zc[m], zc[ring]
    mean_in = float(z_in.mean())
    mean_ring = float(z_ring.mean()) if z_ring.size else 0.0
    std_ring = float(z_ring.std()) if z_ring.size else 0.0
    contrast = polarity * (mean_in - mean_ring)
    g_scale = max(context["grad_median"], 1e-6)
    g_edge = gc[boundary]
    g_ring = gc[ring]

    return {
        "sam_pred_iou": float(node["predicted_iou"]),
        "sam_stability": float(node["stability_score"]),
        "log_area_px": math.log(max(area, 1)),
        "log_area_rel": math.log(max(area, 1) / max(context["median_area"], 1)),
        "log_area_frac": math.log(max(farea, 1) / max(context["content_area"], 1)),
        "circularity": float(node["circularity"]),
        "solidity": float(node["solidity"]),
        "log_aspect": 0.5 * math.log(eig[1] / eig[0]),
        "extent": farea / bbox_area,
        "thickness_rel": thickness / max(math.sqrt(farea / math.pi), 1e-6),  # 1 for a disk, small for a needle
        "has_holes": float(farea > area),
        "hole_frac": (farea - area) / max(farea, 1),
        "touches_border": float(bool(node["touches_border"])),
        "touches_exclusion": float(bool(node["touches_exclusion"])),
        "mean_in": polarity * mean_in,
        "std_in": float(z_in.std()),
        "p10_in": polarity * float(np.percentile(z_in, 10 if polarity > 0 else 90)),
        "p90_in": polarity * float(np.percentile(z_in, 90 if polarity > 0 else 10)),
        "mean_ring": polarity * mean_ring,
        "std_ring": std_ring,
        "contrast": contrast,
        "contrast_abs": abs(contrast),
        "contrast_snr": abs(mean_in - mean_ring) / (std_ring + 0.1),
        "core_minus_rim": (polarity * float(zc[core].mean() - zc[rim].mean())) if core.any() and rim.any() else 0.0,
        "edge_mean": math.log(float(g_edge.mean()) / g_scale + 1e-3),
        "edge_strong_frac": float((g_edge > context["grad_p90"]).mean()),
        "edge_vs_ring": math.log((float(g_edge.mean()) + 1e-6) / (float(g_ring.mean()) + 1e-6)) if g_ring.size else 0.0,
        "grad_in": math.log(float(gc[f & ~boundary].mean()) / g_scale + 1e-3) if (f & ~boundary).any() else 0.0,
        "step2_edge_contrast": float(node["edge_contrast"]),
    }


def _labels(folder):
    path = folder / "labels.csv"
    if not path.exists():
        return {}
    with path.open(newline="", encoding="utf-8-sig") as handle:
        return {row["candidate_id"]: row for row in csv.DictReader(handle)}


def _rules(run_dir, panel):
    """Current pipeline's decision per node: Step 4 role, and whether Step 6 reports it as a particle."""
    roles = pd.read_csv(run_dir / "resolve" / f"{panel}__roles.csv").set_index("node_id")["role"]
    particles_csv = run_dir / "measure" / f"{panel}__particles.csv"
    reported = set(pd.read_csv(particles_csv)["particle_id"].astype(int)) if particles_csv.exists() else set()
    return roles, reported


EXCLUDED = "data/excluded_panels.csv"


def excluded_panels(repo):
    """Images removed from all work (``data/excluded_panels.csv``: panel_id, reason)."""
    path = Path(repo) / EXCLUDED
    return set(pd.read_csv(path)["panel_id"]) if path.exists() else set()


def load_candidates(repo, folders=FOLDERS):
    """Every outline in the review folders, with its folder, source, decision and tags.

    Outlines of images listed in ``data/excluded_panels.csv`` are left out.
    """
    repo = Path(repo)
    excluded = excluded_panels(repo)
    candidates = []
    for folder, source in folders:
        folder = repo / folder
        manifest = json.loads((folder / "manifest.json").read_text())
        labels = _labels(folder)
        for c in manifest["candidates"]:
            if c["panel_id"] in excluded:
                continue
            row = labels.get(c["candidate_id"], {})
            candidates.append(dict(c, folder=folder.name, source=source,
                                   decision=row.get("decision", ""), tags=row.get("tags", "")))
    return pd.DataFrame(candidates)


def iter_panels(repo, candidates):
    """Once per image: ``(panel, records, nodes, cleanup, gray, run_dir)``.

    Grouped by image and proposal file together, so outlines from two different Step 2 runs of
    the same image can never be looked up in the wrong node table.
    """
    repo = Path(repo)
    for (panel, proposal_file), group in candidates.groupby(["panel_id", "proposal_file"], sort=True):
        nodes_path = repo / proposal_file
        run_dir = nodes_path.parent.parent
        nodes = pd.read_parquet(nodes_path).set_index("node_id")
        cleanup = json.loads((run_dir / "cleanup" / f"{panel}.json").read_text())
        gray, _ = load_image(repo / group.iloc[0]["source_image"])
        yield panel, group.to_dict(orient="records"), nodes, cleanup, gray, run_dir


def outline_masks(node):
    """The SAM mask and its hole-filled footprint for one Step 2 node."""
    mask = decode_rle(node["rle"]).astype(bool)
    filled = decode_rle(node["filled_rle"]).astype(bool) if isinstance(node.get("filled_rle"), str) \
        else ndimage.binary_fill_holes(mask)
    return mask, filled


def build_feature_table(repo, folders=FOLDERS):
    repo = Path(repo)
    modality = {}
    for manifest in MANIFESTS:
        if (repo / manifest).exists():
            modality.update(pd.read_csv(repo / manifest).set_index("panel_id")["modality"].to_dict())
    rows = []
    for panel, records, nodes, cleanup, gray, run_dir in iter_panels(repo, load_candidates(repo, folders)):
        median, spread = image_scale(gray, cleanup["content_box"])
        z = (gray - median) / spread
        grad = gradient_magnitude(gray)
        x0, y0, x1, y1 = cleanup["content_box"]
        g_content = grad[y0:y1, x0:x1]
        polarity = -1.0 if str(modality.get(panel, cleanup.get("modality", "SEM"))).upper() == "TEM" else 1.0
        context = {
            "median_area": float(nodes["area"].median()),
            "content_area": float((x1 - x0) * (y1 - y0)),
            "grad_median": float(np.median(g_content)),
            "grad_p90": float(np.percentile(g_content, 90)),
        }
        roles, reported = _rules(run_dir, panel)
        for c in records:
            node = nodes.loc[int(c["node_id"])]
            mask, filled = outline_masks(node)
            features = measure(mask, filled, z, grad, polarity, dict(context, node=node))
            decision = c["decision"]
            rows.append({
                "candidate_id": c["candidate_id"], "folder": c["folder"], "source": c["source"],
                "split": c["split"], "panel_id": panel, "paper_id": c["field_group"] if c["source"] == "literature" else panel.split("__")[0],
                "image_group": c["field_group"], "node_id": int(c["node_id"]),
                "modality": "TEM" if polarity < 0 else "SEM",
                "decision": decision, "tags": c["tags"],
                "label": 1 if decision in POSITIVE else 0 if decision in NEGATIVE else np.nan,
                "rules_role": roles.get(int(c["node_id"]), ""),
                "rules_reported_particle": int(int(c["node_id"]) in reported),
                **features,
            })
    return pd.DataFrame(rows)


def single_feature_auc(table, features=FEATURES):
    """How well each feature alone separates particle from background (0.5 = no better than chance)."""
    data = table[table.split.eq("train") & table.label.notna()]
    y = data.label.to_numpy()
    out = []
    for name in features:
        x = data[name].to_numpy(dtype=float)
        ok = np.isfinite(x)
        ranks = pd.Series(x[ok]).rank().to_numpy()
        pos = y[ok] == 1
        n1, n0 = pos.sum(), (~pos).sum()
        auc = (ranks[pos].sum() - n1 * (n1 + 1) / 2) / max(n1 * n0, 1)
        out.append((name, auc, "particles higher" if auc >= 0.5 else "particles lower", max(auc, 1 - auc)))
    return pd.DataFrame(out, columns=["feature", "auc", "direction", "separation"]).sort_values("separation", ascending=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--repo", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    out = args.out or args.repo / "runs/verifier_features_v1"
    out.mkdir(parents=True, exist_ok=True)
    table = build_feature_table(args.repo)
    table.to_csv(out / "measured_features.csv", index=False)
    auc = single_feature_auc(table)
    auc.to_csv(out / "single_feature_separation_train.csv", index=False)
    labeled = table[table.label.notna()]
    print(f"{len(table)} outlines, {len(labeled)} labeled particle/background, {len(FEATURES)} features")
    print(labeled.groupby(["split", "source"]).label.agg(["count", "sum"]).rename(columns={"sum": "particles"}).to_string())
    print(f"Missing values: {int(table[list(FEATURES)].isna().sum().sum())}")
    print(f"Written: {out / 'measured_features.csv'}")


if __name__ == "__main__":
    main()
