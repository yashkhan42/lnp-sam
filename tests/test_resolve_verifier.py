"""Step 4 with the v5 verifier: its calls replace the particle tests; the tree and hole rules stay."""

import numpy as np

from lnpsam import graph, measure, proposals, resolve
from toys import BG, CAVITY, CFG, PARTICLE, SEED_CENTERS, SEED_R, SHAPE
from toys import disk_mask as _disk


def _resolve(draw, masks, calls, default="particle", cfg=CFG):
    """Toy panel resolved with verifier ``calls`` ({mask index: call}); seeds default to ``default``."""
    gray = np.full(SHAPE, BG, dtype=np.float32)
    seeds = [_disk(c, SEED_R) for c in SEED_CENTERS]
    for mask, value in list(draw) + [(s, PARTICLE) for s in seeds]:
        gray[mask] = value
    gray = np.clip(gray + np.random.default_rng(0).normal(0, 0.02, SHAPE).astype(np.float32), 0, 1)
    annotations = [{"segmentation": m, "predicted_iou": 0.95, "stability_score": 0.95, "point_coords": [[0.0, 0.0]]}
                   for m in list(masks) + seeds]
    content_mask = np.ones(SHAPE, dtype=bool)
    nodes = proposals.postprocess_proposals(
        annotations, gray, exclusion=np.zeros(SHAPE, dtype=bool), content_mask=content_mask,
        content_box=(0, 0, SHAPE[1], SHAPE[0]), crop_offset=(0, 0), sam_config=cfg["sam"])
    g = graph.run_graph(nodes, cfg)
    verdicts = {n["node_id"]: calls.get(n["node_id"], default) for n in g.nodes if n["is_representative"]}
    result = resolve.run_resolve(g, gray, content_mask, "TEM", None, cfg, verdicts=verdicts)
    for n in result.nodes:
        assert n["role"] in resolve.ROLES and n["rule_id"]
    return result, {n["node_id"]: n for n in result.nodes}


def test_background_call_drops_the_outline_and_promotes_what_is_inside():
    big, inner = _disk((70, 70), 40), _disk((70, 70), 12)
    result, nodes = _resolve([(inner, PARTICLE)], [big, inner], {0: "background", 1: "particle"})
    assert (nodes[0]["role"], nodes[0]["rule_id"]) == ("background", "V-BG")
    assert (nodes[1]["role"], nodes[1]["rule_id"]) == ("particle", "V-PARTICLE")
    assert nodes[1]["parent"] is None
    assert result.panel["verifier"] is True


def test_particle_call_overrules_the_background_rule():
    patch = _disk((60, 150), 15)  # background-level: the rules call it bg_patch
    _, nodes = _resolve([], [patch], {0: "particle"})
    assert (nodes[0]["role"], nodes[0]["rule_id"]) == ("particle", "V-PARTICLE")


def test_size_floor_still_applies():
    speck = np.zeros(SHAPE, dtype=bool)
    speck[20:22, 20:23] = True
    _, nodes = _resolve([(speck, PARTICLE)], [speck], {0: "particle"})
    assert nodes[0]["role"] == "speck"


def test_cluster_call_makes_an_aggregate_of_its_particle_children():
    centers = [(50, 50), (50, 85), (50, 120), (85, 67), (85, 102)]
    disks = [_disk(c, 16) for c in centers]
    blob = np.logical_or.reduce([_disk(c, 19) for c in centers])
    calls = {0: "cluster", 1: "particle", 2: "particle", 3: "background", 4: "particle", 5: "particle"}
    _, nodes = _resolve([(blob, PARTICLE)], [blob] + disks, calls)
    assert (nodes[0]["role"], nodes[0]["rule_id"]) == ("aggregate", "V-CLUSTER")
    for i in (1, 2, 4, 5):
        assert nodes[i]["role"] == "particle" and nodes[i]["aggregate_id"] == 0
    assert nodes[3]["role"] != "particle"


def test_cluster_without_member_outlines_is_an_aggregate_with_no_members():
    blob = np.logical_or.reduce([_disk(c, 19) for c in [(50, 50), (50, 85)]])
    result, nodes = _resolve([(blob, PARTICLE)], [blob], {0: "cluster"})
    assert (nodes[0]["role"], nodes[0]["rule_id"]) == ("aggregate", "V-CLUSTER")
    measured = measure.run_measure(result, "toy", "toy", None, "none", CFG)
    rows = {a["aggregate_id"]: a for a in measured.panel["aggregates"]}
    assert rows[0]["n_members"] == 0
    assert 0 not in set(measured.particles["particle_id"])


def test_two_particles_filling_a_cluster_outline_are_split_as_before():
    a, b = _disk((60, 50), 22), _disk((60, 90), 22)
    _, nodes = _resolve([(a | b, PARTICLE)], [a | b, a, b], {0: "cluster", 1: "particle", 2: "particle"})
    assert (nodes[0]["role"], nodes[0]["rule_id"]) == ("merged", "C-SPLIT")
    assert nodes[1]["role"] == nodes[2]["role"] == "particle"


def test_particle_outline_with_two_particle_children_is_split():
    a, b = _disk((60, 50), 22), _disk((60, 90), 22)
    _, nodes = _resolve([(a | b, PARTICLE)], [a | b, a, b], {0: "particle", 1: "particle", 2: "particle"})
    assert nodes[0]["role"] == "merged"


def test_hollow_detection_stays_with_the_rules_whatever_the_hole_is_called():
    outer, cav = _disk((60, 60), 30), _disk((60, 60), 18)
    for call in ("particle", "background", "cluster"):
        result, nodes = _resolve([(outer, PARTICLE), (cav, CAVITY)], [outer, cav], {0: "particle", 1: call})
        assert nodes[0]["role"] == "particle" and nodes[1]["role"] == "cavity"
        measured = measure.run_measure(result, "toy", "toy", None, "none", CFG)
        assert bool(measured.particles.set_index("particle_id").loc[0, "hollow"])


def test_child_the_rules_would_drop_is_kept_when_called_particle():
    outer, small = _disk((80, 80), 45), _disk((60, 95), 9)  # small, off-centre: the rules call it a spot
    _, plain = _resolve([(outer, PARTICLE), (small, PARTICLE)], [outer, small], {0: "particle", 1: "background"})
    assert plain[1]["role"] in ("spot", "unresolved")
    _, nodes = _resolve([(outer, PARTICLE), (small, PARTICLE)], [outer, small], {0: "particle", 1: "particle"})
    assert (nodes[1]["role"], nodes[1]["rule_id"]) == ("particle", "V-CHILD-PARTICLE")


def test_a_twin_outline_inside_a_particle_is_not_counted_twice():
    outer, twin = _disk((80, 80), 30), _disk((80, 80), 27)   # same object outlined twice (area ratio 0.81)
    _, nodes = _resolve([(outer, PARTICLE)], [outer, twin], {0: "particle", 1: "particle"})
    assert nodes[0]["role"] == "particle"
    assert nodes[1]["role"] != "particle"
