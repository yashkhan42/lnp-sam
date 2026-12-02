"""v9 image-level morphology verdict (lnpsam/morphology.py)."""

import pandas as pd
import pytest

from lnpsam import measure
from lnpsam import morphology as m


def rows(**counts):
    """Whole (not edge-cut) particles, 100 px each, by shape: rows(solid=5, hollow=2)."""
    out = []
    for shape, n in counts.items():
        out += [{"shape": shape, "truncated": False, "flags": "", "aggregate_id": None, "area_px": 100}
                for _ in range(n)]
    return out


def test_tier_for_needs_count_and_share():
    cut = {"somewhat": (2, 0.08), "confident": (3, 0.15), "extremely": (5, 0.30)}
    assert m.tier_for(1, 0.20, cut) == "none"        # one call: a single mistake is not evidence
    assert m.tier_for(2, 0.08, cut) == "somewhat"    # cutoffs are inclusive
    assert m.tier_for(3, 0.149, cut) == "somewhat"
    assert m.tier_for(4, 0.20, cut) == "confident"
    assert m.tier_for(5, 0.30, cut) == "extremely"
    assert m.tier_for(9, 0.10, cut) == "somewhat"    # many calls but a low share


def test_hollow_overrides_a_solid_majority():
    v = m.image_verdict(rows(solid=16, hollow=4))     # 20% hollow calls
    assert (v["main"], v["tier"]) == ("hollow", "confident")
    assert v["tiers"]["solid"] == "none"              # solid never overrides hollow evidence
    assert v["secondary"] == []
    assert "4 of 20" in v["reason"] and "likely hollow" in v["reason"]
    v = m.image_verdict(rows(solid=14, hollow=6))     # 30%
    assert (v["main"], v["tier"]) == ("hollow", "extremely")


def test_one_hollow_call_is_not_enough():
    v = m.image_verdict(rows(solid=4, hollow=1))      # 20%, but one call
    assert v["tiers"]["hollow"] == "none"
    assert v["main"] == "solid" and "1 shows a cavity" in v["reason"]


def test_solid_tiers_grow_with_count():
    assert m.image_verdict(rows(solid=6))["tier"] == "somewhat"
    assert m.image_verdict(rows(solid=12))["tier"] == "confident"
    v = m.image_verdict(rows(solid=25))
    assert (v["main"], v["tier"]) == ("solid", "extremely") and "none show a cavity" in v["reason"]


def test_main_and_secondary():
    v = m.image_verdict(rows(rod=13, solid=5, irregular=2), aspect_min=2.4)   # 65% rods
    assert (v["main"], v["tier"]) == ("rod", "extremely")
    assert "aspect ratio at least 2.4" in v["reason"]
    v = m.image_verdict(rows(rod=7, irregular=10, solid=3))                   # 35% and 50%
    assert (v["main"], v["tier"]) == ("irregular", "confident")
    assert [(s["class"], s["tier"]) for s in v["secondary"]] == [("rod", "confident")]
    v = m.image_verdict(rows(rod=9, irregular=8, solid=3))                    # 45% and 40%
    assert (v["main"], v["tier"]) == ("rod", "extremely")
    assert [(s["class"], s["tier"]) for s in v["secondary"]] == [("irregular", "somewhat")]
    assert m.secondary_text(v) == "irregular (Somewhat confident)"


def test_hollow_round_particles_beside_needles():
    # Needles dominate; the few round particles are hollow. Hollow is listed as also present.
    v = m.image_verdict(rows(rod=14, hollow=3, solid=3))
    assert v["main"] == "rod" and v["secondary"][0]["class"] == "hollow"


def test_cluster_uses_area_share():
    parts = rows(solid=10)
    for r in parts[:6]:
        r["aggregate_id"] = 99                     # members: inside the cluster's area
    v = m.image_verdict(parts, [{"aggregate_id": 99, "area_px": 1200}])
    assert v["cluster_area_share"] == pytest.approx(1200 / (1200 + 400))
    assert v["main"] == "cluster" and v["tier"] == "extremely"
    assert v["n_clusters"] == 1 and "1 cluster)" in v["reason"]


def test_edge_cut_and_core_only_particles_are_not_counted():
    parts = rows(solid=3, hollow=2)
    parts += [{"shape": "rod", "truncated": True, "flags": "", "aggregate_id": None, "area_px": 100}] * 10
    parts += [{"shape": "solid", "truncated": False, "flags": "POSSIBLE_CORE_ONLY", "aggregate_id": None,
               "area_px": 100}]
    v = m.image_verdict(parts)
    assert v["n_typed"] == 5 and v["counts"]["rod"] == 0


def test_few_objects_cap_confidence():
    v = m.image_verdict(rows(hollow=2, solid=1))       # 67% hollow, 3 objects
    assert (v["main"], v["tier"]) == ("hollow", "somewhat")
    assert "Only 3 objects counted" in v["reason"]
    v = m.image_verdict(rows(hollow=3))                # no solids: no "typed solid" clause
    assert v["reason"] == "3 of 3 particles (100%) show a cavity. Only 3 objects counted, so confidence is capped."


def test_empty_and_unclear():
    assert m.image_verdict([])["main"] == "empty"
    assert m.verdict_text(m.image_verdict([])) == "No particles detected"
    v = m.image_verdict(rows(solid=4, rod=1, irregular=3, hollow=1))   # nothing clears a cutoff
    assert v["main"] == "none" and v["tier"] == "none"
    assert v["reason"].startswith("No class reaches its cutoff (9 particles: 4 solid")


def test_older_runs_without_shape_fall_back_to_morph():
    old = [{"morph": "hollow", "hollow": True, "truncated": "False", "area_px": 10}] * 3
    old += [{"morph": "solid", "hollow": "False", "truncated": "False", "area_px": 10}] * 7
    v = m.image_verdict(pd.DataFrame(old))
    assert v["counts"]["hollow"] == 3 and v["main"] == "hollow"


def test_config_overrides_defaults():
    cfg = {"morphology": {"min_particles": 2, "hollow": {"extremely": [3, 0.5]}}}
    s = m.settings(cfg)
    assert s["min_particles"] == 2 and s["hollow"]["extremely"] == (3, 0.5)
    assert s["hollow"]["confident"] == (3, 0.15)          # untouched tiers keep the defaults
    v = m.image_verdict(rows(hollow=3, solid=3), cfg=cfg)
    assert v["tier"] == "extremely"


def test_irregular_flag_and_shape_precedence():
    assert m.is_irregular(0.80, "solid", False)
    assert not m.is_irregular(0.84, "solid", False)       # the cutoff is exclusive
    assert not m.is_irregular(0.50, "rod", False)         # rods stay rods
    assert not m.is_irregular(0.50, "solid", True)        # edge-cut outline: shape unknown
    assert m.is_irregular(0.50, "solid", True, {"skip_truncated": False})
    assert not m.is_irregular(float("nan"), "solid", False)
    assert m.particle_shape("rod", True, True) == "rod"
    assert m.particle_shape("hollow", True, True) == "hollow"
    assert m.particle_shape("solid", False, True) == "irregular"
    assert m.particle_shape("solid", False, False) == "solid"


def test_panel_outputs_carry_the_verdict():
    particles = measure.particle_rows([], "empty_panel", "toy", None)
    assert {"circularity", "irregular", "shape"} <= set(particles.columns)
    panel = measure.panel_summary([], particles, {}, "empty_panel", "toy", None, "missing", 5)
    assert panel["morphology"]["main"] == "empty"
    row = measure.panel_row(panel)
    assert row["morph_main"] == "empty" and row["n_shape_irregular"] == 0
    assert "morphology" not in row and row["morph_share_hollow"] == 0.0
