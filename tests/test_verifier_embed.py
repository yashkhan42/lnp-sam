"""DINOv2 crop, weighting and pooling logic, checked with a stand-in network (no torch needed)."""

import json

import numpy as np
import pandas as pd
import pytest
from PIL import Image

from lnpsam.io import encode_rle
from lnpsam.verifier_embed import GRID, INPUT, embed_outlines, pool, prepare, square_crop


def _disk(shape=(200, 300), cy=60, cx=60, r=20):
    yy, xx = np.mgrid[:shape[0], :shape[1]]
    return (yy - cy) ** 2 + (xx - cx) ** 2 <= r ** 2


def test_crop_keeps_the_whole_outline_with_room_around_it():
    gray = np.random.default_rng(0).random((200, 300)).astype(np.float32)
    mask = _disk()
    image, crop_mask, valid, side = square_crop(gray, mask, fill=0.5)
    assert side == 82                                  # 2 x the 41 px bounding box
    assert crop_mask.sum() == mask.sum()               # nothing cut off
    assert valid.all()                                 # fully inside the image


def test_crop_past_the_image_edge_is_padded_and_marked():
    gray = np.zeros((200, 300), np.float32)
    mask = _disk(cy=5, cx=5, r=4)
    image, crop_mask, valid, side = square_crop(gray, mask, fill=0.7)
    assert side == 32                                  # minimum side
    assert crop_mask.sum() == mask.sum()
    assert 0 < valid.mean() < 1
    assert np.all(image[valid == 0] == pytest.approx(0.7))


def test_patch_weights_follow_the_outline():
    gray = np.full((200, 300), 0.3, np.float32)
    mask = _disk()
    gray[mask] = 0.9
    x, w_in, w_out, side = prepare(gray, mask, 0.0, 1.0)
    assert x.shape == (3, INPUT, INPUT) and x.dtype == np.float32
    assert w_in.sum() == pytest.approx(1) and w_out.sum() == pytest.approx(1)
    grid_in, grid_out = w_in.reshape(GRID, GRID), w_out.reshape(GRID, GRID)
    assert grid_in[7:9, 7:9].min() > 0 and grid_in[0, 0] == 0      # centre in, corners out
    assert grid_out[0, 0] > 0 and grid_out[7:9, 7:9].max() == pytest.approx(0, abs=1e-6)


def test_thin_needle_still_gets_inside_weight():
    gray = np.full((200, 300), 0.3, np.float32)
    mask = np.zeros((200, 300), bool)
    mask[100:102, 20:280] = True                        # 2 px wide, 260 px long
    _, w_in, _, side = prepare(gray, mask, 0.0, 1.0)
    assert side == 520 and (w_in > 0).sum() >= GRID // 2


def test_pooling_is_a_weighted_average():
    patches = np.arange(2 * GRID * GRID * 3, dtype=np.float32).reshape(2, GRID * GRID, 3)
    w = np.zeros((2, GRID * GRID), np.float32)
    w[:, 5] = 1.0
    v_in, v_out = pool(patches, w, np.full_like(w, 1.0 / (GRID * GRID)))
    assert np.allclose(v_in, patches[:, 5]) and np.allclose(v_out, patches.mean(1))


def test_embed_outlines_end_to_end_with_a_stand_in_network(tmp_path):
    rng = np.random.default_rng(1)
    gray = (0.3 + 0.02 * rng.standard_normal((200, 300))).astype(np.float32)
    masks = [_disk(), _disk(cy=150, cx=220, r=10)]
    for m in masks:
        gray[m] = 0.8
    panel = "lab20260602_alkT9__img01"
    (tmp_path / "img").mkdir()
    Image.fromarray((np.clip(gray, 0, 1) * 255).astype(np.uint8)).save(tmp_path / "img/a.png")
    run_dir = tmp_path / "runs/lab_sem_v1" / panel
    for sub in ("proposals", "cleanup"):
        (run_dir / sub).mkdir(parents=True)
    pd.DataFrame([{"node_id": i, "rle": encode_rle(m), "filled_rle": encode_rle(m)} for i, m in enumerate(masks)]
                 ).to_parquet(run_dir / "proposals" / f"{panel}__nodes.parquet")
    (run_dir / "cleanup" / f"{panel}.json").write_text(json.dumps({"content_box": [0, 0, 300, 200]}))
    folder = tmp_path / "runs/review"
    folder.mkdir()
    cands = [{"candidate_id": f"{panel}:k:{i}", "panel_id": panel, "node_id": i, "split": "train",
              "field_group": "g", "source_image": "img/a.png",
              "proposal_file": f"runs/lab_sem_v1/{panel}/proposals/{panel}__nodes.parquet"} for i in range(2)]
    (folder / "manifest.json").write_text(json.dumps({"candidates": cands}))

    def fake_network(batch):                            # patch vector = mean brightness of that patch
        n = batch.shape[0]
        tiles = batch[:, 0].reshape(n, GRID, INPUT // GRID, GRID, INPUT // GRID).mean(axis=(2, 4))
        patches = np.repeat(tiles.reshape(n, GRID * GRID, 1), 4, axis=2)
        return patches.mean(1), patches

    table = embed_outlines(tmp_path, fake_network, folders=(("runs/review", "lab"),), batch_size=1, log=lambda *_: None)
    assert table.candidate_id.tolist() == [c["candidate_id"] for c in cands]
    assert table.shape[1] == 5 + 3 * 4
    assert (table["in_000"] > table["out_000"] + 1).all()   # bright particles on a darker background
