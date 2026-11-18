"""DINOv2 features for the particle/background verifier (step 2 of the classifier).

    .venv/bin/python -m lnpsam.verifier_embed

For every outline in the review folders, a square crop centred on the outline (the outline
spans about half of it, so the surroundings are in view) is resized to 224 x 224 and passed
through a frozen, pretrained DINOv2 ViT-S/14. The network cuts the crop into a 16 x 16 grid of
patches and describes each patch with 384 numbers. Three summaries are kept per outline:

- ``in_*``:  average of the patches under the outline, each weighted by how much of it the
  outline covers (what the outline itself looks like);
- ``out_*``: the same for the rest of the crop (what its surroundings look like);
- ``cls_*``: the network's own summary of the whole crop.

Nothing is trained and no labels are read here. The first run downloads the DINOv2 code from
GitHub (pinned commit) and the weights (~85 MB) from Meta's server into the torch hub cache;
later runs reuse the cache. CPU is the default so repeated runs give the same numbers.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

from .verifier_features import FOLDERS, iter_panels, load_candidates, outline_masks

DINOV2_REPO = "facebookresearch/dinov2:7764ea0f912e53c92e82eb78a2a1631e92725fc8"
MODEL = "dinov2_vits14"
INPUT = 224                       # pixels; 16 x 16 patches of 14 px
PATCH = 14
GRID = INPUT // PATCH
CONTEXT = 2.0                     # crop side = CONTEXT x the outline's longer bounding-box side
MIN_SIDE = 32                     # pixels in the original image
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], np.float32)


def intensity_range(gray, content_box):
    """1st and 99th percentile of the content area: the image is stretched to this range."""
    x0, y0, x1, y1 = content_box
    lo, hi = np.percentile(gray[y0:y1, x0:x1], [1, 99])
    return float(lo), float(max(hi, lo + 1e-3))


def square_crop(gray, mask, fill, context=CONTEXT, min_side=MIN_SIDE):
    """Square crop centred on the outline's bounding box, padded with ``fill`` past the image edge.

    Returns ``(image, mask, valid, side)``: float32 crops of the image and the outline, the
    part of the crop that lies inside the image, and the side length in original pixels.
    """
    ys, xs = np.nonzero(mask)
    cy, cx = (ys.min() + ys.max() + 1) / 2, (xs.min() + xs.max() + 1) / 2
    side = int(max(min_side, round(context * max(np.ptp(ys) + 1, np.ptp(xs) + 1))))
    y0, x0 = int(round(cy - side / 2)), int(round(cx - side / 2))
    H, W = gray.shape
    sy0, sx0, sy1, sx1 = max(y0, 0), max(x0, 0), min(y0 + side, H), min(x0 + side, W)
    image = np.full((side, side), fill, np.float32)
    crop_mask = np.zeros((side, side), np.float32)
    valid = np.zeros((side, side), np.float32)
    image[sy0 - y0:sy1 - y0, sx0 - x0:sx1 - x0] = gray[sy0:sy1, sx0:sx1]
    crop_mask[sy0 - y0:sy1 - y0, sx0 - x0:sx1 - x0] = mask[sy0:sy1, sx0:sx1]
    valid[sy0 - y0:sy1 - y0, sx0 - x0:sx1 - x0] = 1.0
    return image, crop_mask, valid, side


def _resize(array, size, resample):
    return np.asarray(Image.fromarray(array.astype(np.float32)).resize((size, size), resample))  # mode "F"


def prepare(gray, mask, lo, hi):
    """Network input (3 x 224 x 224) and per-patch weights for the outline and its surroundings."""
    fill = float(np.median(gray))
    image, crop_mask, valid, side = square_crop(gray, mask, fill)
    stretched = np.clip((_resize(image, INPUT, Image.BILINEAR) - lo) / (hi - lo), 0.0, 1.0)
    x = (stretched[None] - IMAGENET_MEAN[:, None, None]) / IMAGENET_STD[:, None, None]
    cover = _resize(crop_mask, GRID, Image.BOX).ravel()     # share of each patch inside the outline
    inside_image = _resize(valid, GRID, Image.BOX).ravel()
    w_in = cover.copy()
    if w_in.sum() < 1e-6:                                    # cannot happen for a non-empty mask; guard anyway
        w_in[np.argmax(cover)] = 1.0
    w_out = np.clip(inside_image - cover, 0.0, None)
    if w_out.sum() < 1e-6:
        w_out = np.ones_like(w_out)
    return x.astype(np.float32), w_in / w_in.sum(), w_out / w_out.sum(), side


def pool(patches, w_in, w_out):
    """Weighted averages of patch vectors: ``patches`` is (N, 256, D), weights are (N, 256)."""
    return np.einsum("np,npd->nd", w_in, patches), np.einsum("np,npd->nd", w_out, patches)


def load_model(name=MODEL, device="cpu", pretrained=True):
    import torch

    model = torch.hub.load(DINOV2_REPO, name, pretrained=pretrained, trust_repo=True, skip_validation=True)
    model.eval().to(device)

    def run(batch):
        with torch.inference_mode():
            out = model.forward_features(torch.from_numpy(batch).to(device))
        return (out["x_norm_clstoken"].float().cpu().numpy(),
                out["x_norm_patchtokens"].float().cpu().numpy())

    return run


def weights_file(name=MODEL):
    import torch

    path = Path(torch.hub.get_dir()) / "checkpoints" / f"{name}_pretrain.pth"
    if not path.exists():
        return None, None
    return str(path), hashlib.sha256(path.read_bytes()).hexdigest()


def embed_masks(gray, masks, content_box, run, batch_size=32):
    """In/out/cls vectors for masks of one image, computed exactly as for training.

    ``masks`` is a list of full-image bool masks. Returns three (N, D) arrays.
    """
    lo, hi = intensity_range(gray, content_box)
    vectors = {"in": [], "out": [], "cls": []}
    for start in range(0, len(masks), batch_size):
        prepared = [prepare(gray, m, lo, hi) for m in masks[start:start + batch_size]]
        cls, patches = run(np.stack([x for x, _, _, _ in prepared]))
        if patches.shape[1] != GRID * GRID:
            raise ValueError(f"expected {GRID * GRID} patches, got {patches.shape[1]}")
        v_in, v_out = pool(patches, np.stack([w for _, w, _, _ in prepared]), np.stack([w for _, _, w, _ in prepared]))
        vectors["in"].append(v_in)
        vectors["out"].append(v_out)
        vectors["cls"].append(cls)
    if not masks:
        return np.zeros((0, 0)), np.zeros((0, 0)), np.zeros((0, 0))
    return tuple(np.concatenate(vectors[k]) for k in ("in", "out", "cls"))


def embed_outlines(repo, run, folders=FOLDERS, batch_size=32, log=print):
    """One row per outline: identifiers, crop side, and the in_/out_/cls_ vectors.

    ``run`` maps a float32 batch (N, 3, 224, 224) to ``(cls (N, D), patches (N, 256, D))``.
    """
    candidates = load_candidates(repo, folders)
    rows, vectors = [], {"in": [], "out": [], "cls": []}
    pending = []

    def flush():
        if not pending:
            return
        cls, patches = run(np.stack([p[0] for p in pending]))
        if patches.shape[1] != GRID * GRID:
            raise ValueError(f"expected {GRID * GRID} patches, got {patches.shape[1]}")
        v_in, v_out = pool(patches, np.stack([p[1] for p in pending]), np.stack([p[2] for p in pending]))
        vectors["in"].append(v_in)
        vectors["out"].append(v_out)
        vectors["cls"].append(cls)
        pending.clear()

    done, start = 0, time.time()
    for panel, records, nodes, cleanup, gray, _ in iter_panels(repo, candidates):
        lo, hi = intensity_range(gray, cleanup["content_box"])
        for c in records:
            mask, _ = outline_masks(nodes.loc[int(c["node_id"])])
            x, w_in, w_out, side = prepare(gray, mask, lo, hi)
            pending.append((x, w_in, w_out))
            rows.append({"candidate_id": c["candidate_id"], "folder": c["folder"], "panel_id": panel,
                         "node_id": int(c["node_id"]), "crop_side_px": side})
            if len(pending) == batch_size:
                flush()
        done += len(records)
        log(f"  {done}/{len(candidates)} outlines  ({time.time() - start:.0f} s)  {panel}")
    flush()
    table = pd.DataFrame(rows)
    for kind in ("in", "out", "cls"):
        block = np.concatenate(vectors[kind])
        table = pd.concat([table, pd.DataFrame(block, columns=[f"{kind}_{i:03d}" for i in range(block.shape[1])])],
                          axis=1)
    return table


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--repo", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--out", type=Path)
    parser.add_argument("--device", default="cpu", help="cpu (default, reproducible) or mps")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--folder", help="embed only this folder's outlines (e.g. the hard-example pool)")
    parser.add_argument("--name", default=MODEL, help="output file name, without extension")
    args = parser.parse_args()
    folders = ((args.folder, "lab"),) if args.folder else FOLDERS
    out = args.out or args.repo / "runs/verifier_features_v1"
    out.mkdir(parents=True, exist_ok=True)

    import torch

    torch.manual_seed(0)
    print(f"Loading {MODEL} (first run downloads code and weights) ...")
    run = load_model(MODEL, args.device)
    table = embed_outlines(args.repo, run, folders=folders, batch_size=args.batch_size)
    vector_cols = [c for c in table.columns if c[:3] in ("in_", "out", "cls")]
    if not np.isfinite(table[vector_cols].to_numpy()).all():
        raise SystemExit("Non-finite values in the DINOv2 vectors; nothing written.")
    table.to_parquet(out / f"{args.name}.parquet", index=False)
    weights_path, weights_sha = weights_file(MODEL)
    meta = {"model": MODEL, "hub_repo": DINOV2_REPO, "weights_file": weights_path, "weights_sha256": weights_sha,
            "torch": torch.__version__, "device": args.device, "input_px": INPUT, "patch_px": PATCH,
            "crop_context": CONTEXT, "crop_min_side_px": MIN_SIDE,
            "intensity": "per image, 1st-99th percentile of the content box stretched to 0-1, then ImageNet mean/std",
            "vectors": {"in": "patch vectors weighted by outline coverage",
                        "out": "patch vectors weighted by (inside image - outline coverage)",
                        "cls": "class token of the crop"},
            "outlines": len(table), "dim": len(vector_cols) // 3, "folders": [f for f, _ in folders]}
    (out / f"{args.name}.json").write_text(json.dumps(meta, indent=1))
    print(f"{len(table)} outlines x {len(vector_cols)} numbers written: {out / (args.name + '.parquet')}")
    print(f"Weights sha256: {weights_sha}")


if __name__ == "__main__":
    main()
