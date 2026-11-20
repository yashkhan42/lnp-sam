"""Tests for Step 4 Resolve (spec 8, 11).

Toy TEM-like panels (background 0.8, particle 0.3, cavity 0.6, spec 11) with
hand-built masks. Nodes go through the real Step-2 post-processing and Step-3
graph, so features and relations are computed exactly as in the pipeline.
"""

import copy

import numpy as np
import pandas as pd
from scipy import ndimage
from skimage.draw import polygon

from lnpsam import graph, proposals, resolve
from toys import BG, CAVITY, CFG, PARTICLE, SEED_CENTERS, SEED_R, SHAPE
from toys import build_panel as _panel
from toys import by_id as _by_id
from toys import cfg_with as _cfg
from toys import disk_mask as _disk
from toys import roles as _roles


def test_seeds_set_panel_levels():
    result, _ = _panel([], [])
    panel = result.panel
    assert panel["n_seeds"] == 3
    assert panel["seed_mode"] == "strict"
    assert abs(panel["mu_bg"] - BG) < 0.02
    assert abs(panel["mu_p"] - PARTICLE) < 0.02
    assert panel["flags"] == []
    assert panel["role_counts"]["particle"] == 3


def test_hollow_particle_outer_cavity_center_dot():
    """Spec 11: outer mask, cavity mask, center dot -> 1 particle, 1 cavity, 1 spot."""
    outer, cav, dot = _disk((60, 60), 30), _disk((60, 60), 18), _disk((60, 60), 4)
    result, ids = _panel([(outer, PARTICLE), (cav, CAVITY), (dot, PARTICLE)], [outer, cav, dot])
    assert _roles(result, ids) == ["particle", "cavity", "spot"]
    nodes = _by_id(result)
    assert nodes[ids[1]]["parent"] == ids[0]
    assert nodes[ids[1]]["rule_id"] == "C-CAVITY"
    assert nodes[ids[0]]["n_spots"] == 1


def test_three_touching_disks_and_gap():
    """Spec 11: three touching disks plus the gap between them -> 3 particle, 1 gap."""
    r = 25
    centers = [(60, 60), (60, 108), (60 + 41.6, 84)]  # pairwise ~48 px < 2r: touching
    disks = [_disk(c, r) for c in centers]
    tri = np.zeros(SHAPE, dtype=bool)
    rr, cc = polygon([c[0] for c in centers], [c[1] for c in centers], shape=SHAPE)
    tri[rr, cc] = True
    gap = tri & ~np.logical_or.reduce(disks)
    result, ids = _panel([(d, PARTICLE) for d in disks], disks + [gap])
    assert _roles(result, ids) == ["particle", "particle", "particle", "gap"]
    assert _by_id(result)[ids[3]]["rule_id"] == "R-GAP"


def test_border_cut_particle_with_pore():
    """Spec 11: particle cut by the border keeps its pore as cavity/spot, not a particle."""
    outer, pore = _disk((60, 10), 30), _disk((60, 18), 8)
    result, ids = _panel([(outer, PARTICLE), (pore, CAVITY)], [outer, pore])
    nodes = _by_id(result)
    particle, pore_node = nodes[ids[0]], nodes[ids[1]]
    assert particle["role"] == "particle"
    assert particle["truncated"] is True
    assert pore_node["role"] in ("cavity", "spot")
    assert pore_node["truncated"] is True  # 8.5: flags propagate to cavity/spot
    assert result.panel["n_truncated"] == 1


def test_orphan_cavity_when_only_cavity_mask_given():
    """Spec 11: hollow particle drawn, only the cavity mask given -> orphan (cavity)."""
    outer, cav = _disk((60, 60), 30), _disk((60, 60), 18)
    result, ids = _panel([(outer, PARTICLE), (cav, CAVITY)], [cav])
    node = _by_id(result)[ids[0]]
    assert node["role"] == "orphan"
    assert node["subtype"] == "cavity"


def test_dumbbell_is_merged_into_two_particles():
    """Spec 11: dumbbell mask containing two disk masks -> merged parent, 2 particles."""
    a, b = _disk((60, 50), 22), _disk((60, 90), 22)
    dumbbell = a | b
    result, ids = _panel([(dumbbell, PARTICLE)], [dumbbell, a, b])
    assert _roles(result, ids) == ["merged", "particle", "particle"]
    nodes = _by_id(result)
    assert nodes[ids[0]]["rule_id"] == "C-SPLIT"
    assert nodes[ids[1]]["parent"] is None
    assert nodes[ids[1]]["split_from"] == ids[0]


def test_blob_with_five_disks_is_aggregate():
    """Spec 11: blob containing 5 disk masks -> aggregate with 5 member particles."""
    centers = [(50, 50), (50, 85), (50, 120), (85, 67), (85, 102)]
    disks = [_disk(c, 16) for c in centers]
    blob = np.logical_or.reduce([_disk(c, 19) for c in centers])
    result, ids = _panel([(blob, PARTICLE)], [blob] + disks)
    nodes = _by_id(result)
    assert nodes[ids[0]]["role"] == "aggregate"
    assert nodes[ids[0]]["rule_id"] == "C-AGG"
    for i in ids[1:]:
        assert nodes[i]["role"] == "particle"
        assert nodes[i]["aggregate_id"] == ids[0]


def test_iou_duplicate_keeps_duplicate_role():
    """Spec 11: two masks with IoU 0.9 -> one representative, one duplicate."""
    a = _disk((60, 60), 25)
    b = np.roll(a, 1, axis=1)
    result, ids = _panel([(a, PARTICLE)], [a, b])
    assert sorted(_roles(result, ids)) == ["duplicate", "particle"]


def test_speck_and_bg_patch_roots():
    speck = np.zeros(SHAPE, dtype=bool)
    speck[20:22, 20:23] = True  # 6 px >= min_piece_px, eqdiam 2.8 < d_min
    patch = _disk((60, 150), 15)  # background-level mask, no particle contact
    result, ids = _panel([], [speck, patch])
    assert _roles(result, ids) == ["speck", "bg_patch"]


def test_no_seeds_falls_back_and_flags_panel():
    edge = _disk((60, 5), 25)
    result, _ = _panel([(edge, PARTICLE)], [edge], with_seeds=False)
    assert "NO_SEEDS" in result.panel["flags"]
    assert result.panel["d_min_source"] == "floor"


def test_calibrated_d_min_uses_min_particle_nm():
    outer = _disk((60, 60), 20)
    gray = np.full(SHAPE, BG, dtype=np.float32)
    gray[outer] = PARTICLE
    content_mask = np.ones(SHAPE, dtype=bool)
    nodes = proposals.postprocess_proposals(
        [{"segmentation": outer, "predicted_iou": 0.95, "stability_score": 0.95,
          "point_coords": [[0.0, 0.0]]}],
        gray, np.zeros(SHAPE, dtype=bool), content_mask, (0, 0, 200, 200), (0, 0), CFG["sam"],
    )
    result = resolve.run_resolve(graph.run_graph(nodes, CFG), gray, content_mask, "TEM", 0.5, CFG)
    assert result.panel["d_min_source"] == "calibrated"
    assert result.panel["d_min"] == CFG["resolve"]["min_particle_nm"] / 0.5


# --------------------------------------------------------------------------- #
# v3 amendments (each also checked with its switch restoring the original rule)
# --------------------------------------------------------------------------- #
def _hollow(hole_centers, hole_r=5, outer_r=30, center=(60, 60)):
    outer = _disk(center, outer_r)
    holes = [_disk(c, hole_r) for c in hole_centers]
    draw = [(outer, PARTICLE)] + [(h, CAVITY) for h in holes]
    return draw, [outer] + holes


def test_single_small_centred_hole_is_cavity():
    """v3 E: one hole near the centre makes the particle hollow, whatever its size."""
    draw, masks = _hollow([(61, 61)])  # hole diameter ~0.17 of the particle's
    result, ids = _panel(draw, masks)
    assert _roles(result, ids) == ["particle", "cavity"]
    original, ids = _panel(draw, masks, cfg=_cfg(cavity={"rule": "size"}))
    assert _roles(original, ids) == ["particle", "spot"]


def test_two_holes_are_spots():
    """v3 E: more than one hole -> no cavity; every hole is a spot."""
    draw, masks = _hollow([(60, 50), (60, 70)])
    result, ids = _panel(draw, masks)
    assert _roles(result, ids) == ["particle", "spot", "spot"]
    assert {_by_id(result)[i]["rule_id"] for i in ids[1:]} == {"C-HOLE-SPOT"}
    assert _by_id(result)[ids[0]]["n_spots"] == 2


def test_off_centre_hole_is_cavity():
    """v8: no centre rule; the single hole may sit anywhere inside the particle."""
    draw, masks = _hollow([(60, 80)])  # centroid offset ~0.67 of the radius
    result, ids = _panel(draw, masks)
    assert _roles(result, ids) == ["particle", "cavity"]
    v7, ids = _panel(draw, masks, cfg=_cfg(cavity={"centre_rule": True}))
    assert _roles(v7, ids) == ["particle", "spot"]


def test_overlapping_masks_of_one_hole_count_once():
    """SAM often outlines one hole twice; overlapping hole masks are one hole."""
    outer = _disk((60, 60), 30)
    hole_a, hole_b = _disk((60, 58), 6), _disk((60, 62), 6)
    result, ids = _panel(
        [(outer, PARTICLE), (hole_a | hole_b, CAVITY)], [outer, hole_a, hole_b]
    )
    roles = _roles(result, ids)
    assert roles[0] == "particle"
    assert sorted(roles[1:]) == ["cavity", "spot"]


def test_seed_polarity_check_rejects_background_holes():
    """v3 A: bright round holes are not seeds on a TEM panel (particles are dark)."""
    holes = [_disk((40, x), 12) for x in (40, 90, 140)]
    gray_draw = [(h, 0.97) for h in holes]
    result, ids = _panel(gray_draw, holes)
    assert not set(ids) & set(result.panel["seed_ids"])
    assert "POLARITY_MISMATCH" not in result.panel["flags"]
    original, ids = _panel(gray_draw, holes, cfg=_cfg(seed_polarity_check=False))
    assert set(ids) <= set(original.panel["seed_ids"])


def test_rim_dark_particle_with_background_interior_is_particle():
    """v3 B: R-BGPATCH tests pl, so a dark rim with a light interior is a particle."""
    outer, inner = _disk((60, 60), 30), _disk((60, 60), 25)
    draw = [(outer, PARTICLE), (inner, BG)]
    result, ids = _panel(draw, [outer])
    node = _by_id(result)[ids[0]]
    assert node["rho_in"] <= CFG["resolve"]["rho_bg_max"] < node["pl"]
    assert node["role"] == "particle"
    original, ids = _panel(draw, [outer], cfg=_cfg(bg_rules_use="rho_in"))
    assert _roles(original, ids) == ["bg_patch"]


def test_specks_are_not_aggregate_members():
    """v3 C: one particle-sized child plus specks is not an aggregate."""
    outer, inner = _disk((60, 60), 30), _disk((60, 60), 20)
    specks = []
    for y, x in ((40, 75), (78, 45)):
        m = np.zeros(SHAPE, dtype=bool)
        m[y:y + 2, x:x + 2] = True  # 4 px, eqdiam 2.3 < d_min
        specks.append(m)
    draw = [(outer, PARTICLE)]
    result, ids = _panel(draw, [outer, inner] + specks)
    assert _by_id(result)[ids[0]]["role"] == "particle"
    original, ids = _panel(draw, [outer, inner] + specks, cfg=_cfg(group_members_only=False))
    assert _by_id(original)[ids[0]]["role"] == "aggregate"


def test_large_round_mask_is_one_particle():
    """v3 D: a round solid mask above particle.max_area_frac is a particle."""
    big = _disk((70, 100), 62)  # area ~12k px > 25% of the 200x200 panel
    result, ids = _panel([(big, PARTICLE)], [big])
    node = _by_id(result)[ids[0]]
    assert (node["role"], node["rule_id"]) == ("particle", "R-PARTICLE-LARGE")
    original, ids = _panel([(big, PARTICLE)], [big], cfg=_cfg(large_round={"enabled": False}))
    assert _roles(original, ids) == ["aggregate"]


def test_speck_sized_hole_does_not_block_cavity():
    """v3 E: hole-like specks smaller than d_min are spots, not a second hole."""
    draw, masks = _hollow([(61, 61)])
    speck = np.zeros(SHAPE, dtype=bool)
    speck[50:52, 72:74] = True  # 4 px, eqdiam 2.3 < d_min
    result, ids = _panel(draw + [(speck, CAVITY)], masks + [speck])
    assert _roles(result, ids) == ["particle", "cavity", "spot"]


def test_particle_bright_centre_is_not_a_hole():
    """v3 E: a centre darker than the rim but still particle-bright is not a hole.

    (SEM edge brightening makes solid spheres look like this.) The original
    size rule calls it a cavity.
    """
    outer, centre = _disk((60, 60), 30), _disk((60, 60), 18)
    draw = [(outer, PARTICLE), (centre, 0.42)]  # rho ~0.76: particle-like
    result, ids = _panel(draw, [outer, centre])
    assert _roles(result, ids)[1] != "cavity"
    original, ids = _panel(draw, [outer, centre], cfg=_cfg(cavity={"rule": "size"}))
    assert _roles(original, ids)[1] == "cavity"


def test_gap_inside_merged_outline_does_not_block_split():
    """v3 C: a gap enclosed by a merged outline is not a child that blocks C-SPLIT."""
    a, b = _disk((60, 50), 22), _disk((60, 90), 22)
    waist = np.zeros(SHAPE, dtype=bool)
    waist[48:72, 66:74] = True
    dumbbell = a | b | waist
    gap = waist & ~(a | b)  # background-level region inside the outline
    result, ids = _panel([(a | b, PARTICLE)], [dumbbell, a, b, gap])
    roles = _roles(result, ids)
    assert roles[:3] == ["merged", "particle", "particle"]
    assert roles[3] in ("gap", "speck")
    original, ids = _panel([(a | b, PARTICLE)], [dumbbell, a, b, gap], cfg=_cfg(group_members_only=False))
    assert _roles(original, ids)[0] != "merged"


def test_frame_filling_particle_is_not_background():
    """v3 F: a round particle filling the frame (Step 2 flags it bg_candidate) is a
    truncated particle, and the rebuilt graph lets it own its pore."""
    big = _disk((115, 120), 95)  # touches the bottom and right edges; > 25% of the panel
    pore = _disk((115, 115), 12)
    draw = [(big, PARTICLE), (pore, CAVITY)]
    result, ids = _panel(draw, [big, pore], with_seeds=False)
    nodes = _by_id(result)
    sphere = nodes[ids[0]]
    assert sphere["bg_candidate"] is False and sphere["frame_particle"] is True
    assert (sphere["role"], sphere["truncated"]) == ("particle", True)
    assert nodes[ids[1]]["role"] == "cavity" and nodes[ids[1]]["parent"] == ids[0]
    assert "FRAME_PARTICLE" in result.panel["flags"]

    original, ids = _panel(draw, [big, pore], with_seeds=False, cfg=_cfg(frame_particle=False))
    assert _roles(original, ids)[0] == "background"


# --------------------------------------------------------------------------- #
# v4 synth_parents: background holes as virtual aggregate parents
# --------------------------------------------------------------------------- #
_FIVE = [(50, 50), (50, 85), (50, 120), (85, 67), (85, 102)]


def _background(*holes):
    """A SAM background mask: the whole panel except ``holes`` and the seeds."""
    seeds = [_disk(c, SEED_R) for c in SEED_CENTERS]
    return ~np.logical_or.reduce([*holes, *seeds])


def _five_disk_blob():
    disks = [_disk(c, 16) for c in _FIVE]
    blob = np.logical_or.reduce([_disk(c, 20) for c in _FIVE])
    return blob, disks


def test_background_hole_is_virtual_aggregate():
    """v4: 5 disks in a background hole, no blob mask -> 1 aggregate, 5 members."""
    blob, disks = _five_disk_blob()
    result, ids = _panel([(blob, PARTICLE)], disks + [_background(blob)])
    aggregates = [n for n in result.nodes if n["role"] == "aggregate"]
    assert len(aggregates) == 1
    agg = aggregates[0]
    assert (agg["virtual"], agg["source"], agg["rule_id"]) == (True, "synth_bg_hole", "R-SYNTH-AGG")
    assert np.array_equal(agg["filled"], ndimage.binary_fill_holes(blob))
    nodes = _by_id(result)
    for i in ids[:5]:
        assert (nodes[i]["role"], nodes[i]["aggregate_id"]) == ("particle", agg["node_id"])
    assert nodes[ids[5]]["role"] == "background"
    # The seeds are holes too; each holds one particle, so C-AGG drops it.
    assert result.panel["synth_parents"] == {
        "n_bg_holes": 4, "n_enclosed": 0, "n_virtual": 4, "n_synth_agg": 1, "n_synth_drop": 3,
    }


def test_background_hole_without_aggregate_is_dropped():
    """v4: a hole holding two particles fails C-AGG; its children type as without it."""
    a, b = _disk((60, 50), 20), _disk((60, 90), 20)
    pair = _disk((60, 50), 22) | _disk((60, 90), 22)
    masks = [a, b, _background(pair)]
    on, ids = _panel([(pair, PARTICLE)], masks)
    off, _ = _panel([(pair, PARTICLE)], masks, cfg=_cfg(synth_parents=False))
    hole = next(n for n in on.nodes if n["virtual"] and np.array_equal(n["filled"], pair))
    assert (hole["role"], hole["rule_id"], hole["children"]) == ("rejected", "R-SYNTH-DROP", [])
    assert _by_id(on)[ids[0]]["graph_parent"] == hole["node_id"]
    # Every SAM node keeps its v3 role and values; only the Step-3 parent differs.
    off_table = resolve.roles_table(off)
    on_table = resolve.roles_table(on)
    on_table = on_table[on_table["node_id"].isin(off_table["node_id"])].reset_index(drop=True)
    columns = [c for c in off_table.columns if c != "graph_parent"]
    pd.testing.assert_frame_equal(on_table[columns], off_table[columns])


def test_synth_parents_off_is_v3():
    """v4 switch off: no virtual nodes, and the same output as a config without the key."""
    blob, disks = _five_disk_blob()
    draw, masks = [(blob, PARTICLE)], disks + [_background(blob)]
    off, _ = _panel(draw, masks, cfg=_cfg(synth_parents=False))
    v3_cfg = copy.deepcopy(CFG)
    del v3_cfg["resolve"]["synth_parents"]
    v3, _ = _panel(draw, masks, cfg=v3_cfg)
    assert not any("virtual" in n for n in off.nodes)
    assert off.panel["role_counts"]["aggregate"] == 0
    assert off.panel == v3.panel
    pd.testing.assert_frame_equal(resolve.roles_table(off), resolve.roles_table(v3))


def test_dim_outline_sam_is_unsure_of_is_background():
    """v6 R-DIM: dim, SAM unsure and isolated -> background."""
    rcfg = copy.deepcopy(CFG["resolve"])
    rcfg["dim_unsure"] = {"enabled": True, "pl_max": 0.70, "pred_iou_max": 0.88, "ring_free_min": 0.70}
    stats = {"content_area": 40000, "d_min": 4.0}
    node = {"bg_candidate": False, "rho_in": 0.6, "eqdiam": 12.0, "circularity": 0.5, "ring_free_frac": 0.95,
            "ring_rho": 0.0, "ring_std": 0.0, "contact": 0.0, "pl": 0.6, "area": 110, "edge_contrast": 0.5,
            "quality": 0.85, "predicted_iou": 0.82}
    assert resolve.root_rule(node, stats, rcfg) == ("background", "R-DIM")
    assert resolve.root_rule(dict(node, predicted_iou=0.93), stats, rcfg) == ("particle", "R-PARTICLE")  # SAM sure
    assert resolve.root_rule(dict(node, pl=0.9), stats, rcfg) == ("particle", "R-PARTICLE")              # not dim
    assert resolve.root_rule(dict(node, ring_free_frac=0.3), stats, rcfg) == ("particle", "R-PARTICLE")  # in a pile
    rcfg["dim_unsure"]["enabled"] = False
    assert resolve.root_rule(node, stats, rcfg) == ("particle", "R-PARTICLE")                            # v5


def test_dim_rule_re_roots_children():
    """An R-DIM root is dropped like any background root: its children are typed again as roots."""
    outer, inner = _disk((60, 60), 30), _disk((60, 60), 12)
    cfg = _cfg(dim_unsure={"enabled": True, "pl_max": 10.0, "pred_iou_max": 0.99})   # every root is dim and unsure
    result, ids = _panel([(outer, PARTICLE)], [outer, inner], cfg=cfg)
    nodes = _by_id(result)
    assert nodes[ids[0]]["rule_id"] == "R-DIM" and nodes[ids[0]]["role"] == "background"
    assert nodes[ids[1]]["parent"] is None and nodes[ids[1]]["rule_id"].startswith("R-")   # typed as a root


def test_border_background_candidate_over_half_the_panel_is_background():
    """v7 R-BG-FRAME: the substrate mask is background even when its mean is particle-like."""
    rcfg = copy.deepcopy(CFG["resolve"])
    rcfg["bg_frame"] = {"enabled": True, "area_frac": 0.5}
    rcfg["large_round"] = {"enabled": False}
    stats = {"content_area": 40000, "d_min": 4.0}
    node = {"bg_candidate": True, "touches_border": True, "rho_in": 0.57, "eqdiam": 190.0, "circularity": 0.6,
            "ring_free_frac": 0.0, "ring_rho": 0.0, "ring_std": 0.0, "contact": 0.0, "pl": 1.3, "area": 30000,
            "edge_contrast": 1.0, "quality": 1.0, "solidity": 0.98}
    assert resolve.root_rule(node, stats, rcfg) == ("background", "R-BG-FRAME")
    assert resolve.root_rule(dict(node, touches_border=False), stats, rcfg) == ("aggregate", "R-LARGE")
    assert resolve.root_rule(dict(node, bg_candidate=False), stats, rcfg) == ("aggregate", "R-LARGE")
    assert resolve.root_rule(dict(node, area=15000), stats, rcfg) == ("aggregate", "R-LARGE")  # under half
    rcfg["bg_frame"]["enabled"] = False
    assert resolve.root_rule(node, stats, rcfg) == ("aggregate", "R-LARGE")                     # v6


# --------------------------------------------------------------------------- #
# v8: C-CAVITY-LIGHT (enclosed region lighter than the shell, TEM)
# --------------------------------------------------------------------------- #
LIGHT = 0.5  # lighter than the shell (0.3), far darker than the background (0.8)


def _light_cfg(**changes):
    cfg = copy.deepcopy(CFG)
    cfg["resolve"]["cavity"]["light_region"].update(changes)
    return cfg


def _light_cavities(result):
    return [n for n in result.nodes if n.get("rule_id") == "C-CAVITY-LIGHT"]


def test_light_centre_without_a_sam_mask_is_a_cavity():
    """SAM outlines only the particle; the lighter centre is found from intensity."""
    outer, centre = _disk((60, 60), 30), _disk((60, 60), 14)
    result, ids = _panel([(outer, PARTICLE), (centre, LIGHT)], [outer])
    assert _roles(result, ids) == ["particle"]
    (cav,) = _light_cavities(result)
    assert cav["role"] == "cavity" and cav["parent"] == ids[0] and cav["virtual"]
    assert cav["source"] == resolve.LIGHT_SOURCE
    assert cav["node_id"] in _by_id(result)[ids[0]]["children"]
    assert abs(cav["eqdiam"] - 28) < 6
    assert result.panel["role_counts"]["cavity"] == 1
    off, _ = _panel([(outer, PARTICLE), (centre, LIGHT)], [outer], cfg=_light_cfg(enabled=False))
    assert not _light_cavities(off) and "n_light_cavities" not in off.panel  # v7 exactly
    sem_only, _ = _panel([(outer, PARTICLE), (centre, LIGHT)], [outer], cfg=_light_cfg(modalities=["SEM"]))
    assert not _light_cavities(sem_only)


def test_off_centre_light_region_is_a_cavity():
    outer, patch = _disk((60, 60), 30), _disk((60, 74), 9)  # 14 px off centre, 7 px of shell left
    result, ids = _panel([(outer, PARTICLE), (patch, LIGHT)], [outer])
    (cav,) = _light_cavities(result)
    assert cav["delta"] > 0.4


def test_solid_sphere_thinning_to_its_edge_has_no_cavity():
    """A solid TEM sphere is darkest at its centre and lighter toward its edge."""
    rings = [(_disk((60, 60), r), v) for r, v in [(30, 0.48), (24, 0.40), (17, 0.33), (9, 0.28)]]
    result, ids = _panel(rings, [rings[0][0]])
    assert _roles(result, ids) == ["particle"]
    assert not _light_cavities(result)


def test_light_patch_reaching_the_outline_is_an_opening():
    """An opening: a light patch that reaches the outline is a cavity too."""
    outer = _disk((60, 60), 30)
    bite = _disk((60, 86), 10) & outer
    result, ids = _panel([(outer, PARTICLE), (bite, LIGHT)], [outer])
    (cav,) = _light_cavities(result)
    assert cav["parent"] == ids[0] and cav["delta"] > 0.5
    enclosed_only, _ = _panel([(outer, PARTICLE), (bite, LIGHT)], [outer], cfg=_light_cfg(open_patch=False))
    assert not _light_cavities(enclosed_only)
    small_only, _ = _panel([(outer, PARTICLE), (bite, LIGHT)], [outer], cfg=_light_cfg(open_min_particle_px=80))
    assert not _light_cavities(small_only)


def test_thin_light_crescent_along_the_edge_is_not_a_cavity():
    """Edge blur or uneven illumination: a thin crescent, not a blob."""
    outer = _disk((60, 60), 30)
    crescent = outer & ~_disk((60, 57), 28) & (np.arange(SHAPE[1])[None, :] > 60)
    result, ids = _panel([(outer, PARTICLE), (crescent, LIGHT)], [outer])
    assert not _light_cavities(result)


def test_two_light_regions_are_not_a_cavity():
    outer = _disk((60, 60), 30)
    a, b = _disk((60, 48), 7), _disk((60, 72), 7)
    result, ids = _panel([(outer, PARTICLE), (a, LIGHT), (b, LIGHT)], [outer])
    assert not _light_cavities(result)


def test_particle_with_a_sam_cavity_is_not_tried_again():
    outer, cav = _disk((60, 60), 30), _disk((60, 60), 14)
    result, ids = _panel([(outer, PARTICLE), (cav, CAVITY)], [outer, cav])
    assert _roles(result, ids) == ["particle", "cavity"]
    assert not _light_cavities(result)


def test_thin_particle_is_not_tried():
    """Slivers (thin edge strips) cannot show a shell around a cavity."""
    strip = np.zeros(SHAPE, dtype=bool)
    strip[40:52, 20:120] = True
    middle = np.zeros(SHAPE, dtype=bool)
    middle[44:48, 40:100] = True
    result, ids = _panel([(strip, PARTICLE), (middle, LIGHT)], [strip])
    assert resolve._inscribed_frac(_by_id(result)[ids[0]]) < 0.6
    assert not _light_cavities(result)
