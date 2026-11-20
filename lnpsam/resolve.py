"""Step 4: Resolve (spec 8) -- give every representative mask a role and rule_id.

Input is the Step-3 :class:`lnpsam.graph.GraphResult`. The order is:

1. Panel statistics (8.1): seeds, background level ``mu_bg``, particle level
   ``mu_p`` and the normalized intensity ``rho``; reference size and ``d_min``.
2. Per-node values (8.2): ``rho_in``, ``rho_rim``, ``pl``, ring values, ``contact``.
3. Roots are typed with the 8.3 table; children of every ``particle`` or
   ``aggregate`` with the 8.4 group rules and then the per-child rules. Children
   of dropped nodes move up and are typed again (8.3 re-rooting, 8.4).
4. Edge flags (8.5): ``truncated`` and ``touches_exclusion`` propagate from a
   particle to its cavity, core and spots.

Nothing is deleted: every representative leaves with ``role`` and ``rule_id``
(8.6), duplicates keep ``role = duplicate``, and C-UNRESOLVED cases are logged.

Interpretations where the spec is silent (all documented on the functions):
- ``ring_free`` (8.2) does not subtract ``bg_candidate`` masks. They are the
  background, as in 8.1 step 2; ``ring_rho`` already tells background from
  particle material, and subtracting them would hide a missed particle that SAM
  merged into its background mask.
- ``contact`` (8.2) ignores the node's own ancestors and descendants: it measures
  contact with neighbours, not with masks nested inside or around it.
- The 8.4 rules apply to ``aggregate`` parents as well as ``particle`` parents
  (8.3 re-rooting keeps children under aggregates, so they need typing). A child
  of an aggregate typed C-STACKED gets ``aggregate_id`` = that aggregate, and the
  children of a C-SPLIT node inherit its ``aggregate_id``.
- Descendants of a ``cavity``, ``core`` or ``orphan`` are all ``spot``
  (rule ``C-SPOT-NESTED``), counted in ``n_spots`` of the owning particle.

v3 amendments (LNP-SAM_MVP_SPEC_AMENDMENTS.md; each has a config switch that
restores the original rule):
- A ``seed_polarity_check``: seeds must lie on the ``polarity_prior`` side of
  ``mu_bg`` (8.1), so pores and background holes cannot become seeds.
- B ``bg_rules_use: pl``: R-BGPATCH tests ``pl`` (rim included), so a particle
  with a background-level interior but a particle-level rim is not called
  background (8.3). R-GAP keeps ``rho_in``: a gap's outline runs along its
  neighbours' edges, so its rim is particle-like by construction.
- C ``group_members_only``: C-SPLIT and C-AGG count only particle-like children
  at least ``d_min`` across (coverage too), so specks do not turn a single
  particle into an aggregate and a gap enclosed by a merged outline does not
  block its split (8.4). After a split every child, members or not, is retyped
  as a root.
- D ``large_round``: a mask above ``particle.max_area_frac`` that is round and
  solid is one particle (``R-PARTICLE-LARGE``), not an R-LARGE aggregate (8.3).
- E ``cavity.rule: single_hole``: a particle is hollow when it has exactly one
  hole near its centre, of any size from ``d_min``. A hole is a child that is
  background-dark (``rho_in < rho_particle_min``) and darker than the shell by
  ``rho_margin``; overlapping masks of the same hole count once, and hole-like
  children smaller than ``d_min`` do not count. Every other hole-like child is a
  spot (``C-HOLE-SPOT``) (8.4).
- F ``frame_particle``: a ``bg_candidate`` that is round and solid and lies on
  the particle side of the rest of the content (brighter on SEM, darker on TEM)
  is one particle filling the frame, not background. Its flag is cleared and
  the Step-3 graph is rebuilt so it can parent its pore (8.1 step 0).

v4 amendment (switch ``synth_parents``; false restores v3 exactly):
- Background holes as aggregate parents. SAM may never propose a whole-cluster
  mask, so C-AGG has no parent. After 8.1 (whose statistics are not
  recomputed), every hole in the unfilled mask of a node still flagged
  ``bg_candidate`` becomes a ``virtual`` node, and the Step-3 relations are
  rebuilt so the SAM masks inside it become its children. A virtual node skips
  8.3 and is typed by C-AGG alone: ``aggregate`` (``R-SYNTH-AGG``) or
  ``rejected`` (``R-SYNTH-DROP``, children re-rooted). A hole that already lies
  inside another mask (7.3) is not inserted. Virtual outlines are not
  observations, so they never enter another node's ring or contact (8.2).

v5 amendment (switch ``verifier.enabled``; off restores v4 exactly):
- A learned verifier (:mod:`lnpsam.verifier`) gives every representative mask a
  call: ``particle``, ``cluster`` or ``background``. Passed to :func:`run_resolve`
  as ``verdicts``, it replaces the hand-set particle tests; the tree (Step 3),
  the size floor (R-SPECK) and the hole and core rules (8.4) stay.
- Roots: ``background`` -> ``background`` (V-BG, children re-rooted);
  ``particle`` -> ``particle`` (V-PARTICLE); ``cluster`` -> ``aggregate``
  (V-CLUSTER). The orphan, gap, bg_patch, large and reject rules are not used.
- Group rules (8.4) count a child as particle-like when its call is
  ``particle``. Under a V-CLUSTER parent, C-SPLIT applies as usual; otherwise
  every particle child becomes a member (no count or coverage minimum), and an
  outline with no members stays an aggregate without members.
- Per-child rules: cavity and core stay. A child the rules would drop (spot,
  unresolved) but the verifier calls ``particle`` (at least ``d_min``, and less
  than half its parent's area, so not the same object outlined twice) is a
  particle (V-CHILD-PARTICLE); one it calls ``cluster`` is an aggregate
  (V-CLUSTER). A C-STACKED particle the verifier calls ``background`` is
  dropped as ``rejected`` (V-CHILD-BG); its children move up.

v7 amendment (switch ``bg_frame.enabled``; false restores v6 exactly):
- R-BG-FRAME: a root that is a Step-2 background candidate, touches the panel
  border and covers more than ``bg_frame.area_frac`` of the content area is
  ``background`` (checked right after R-BG, so before R-LARGE). Fixes the
  whole-background "aggregate" on textured lab SEM substrate.

v8 amendment (switches ``cavity.centre_rule`` and ``cavity.light_region.enabled``;
``true`` / ``false`` restore v7 exactly). Developed on development panels only:
- No centre rule. The single hole (v3 E) may sit anywhere inside the particle,
  also against its outline (a broken SEM shell shows its cavity through the
  opening). The offset test (``delta_max``) stays only for cores.
- C-CAVITY-LIGHT: on TEM a cavity is seen through two shell walls, so it is
  lighter than the shell but nowhere near background-bright, and SAM rarely
  outlines it. Particles without a cavity on a ``light_region`` modality that
  are large, convex and compact enough to show a shell are smoothed and searched
  for a light region of two kinds (:func:`light_region`): enclosed (every path
  to the outline climbs over darker shell; a solid sphere only gets lighter
  toward its edge, so it has none) or an opening (a patch lighter than the
  particle's own radial profile, which may reach the outline; only on particles
  at least ``open_min_particle_px`` across). Exactly one blob-shaped region of
  at least ``r_min`` of the diameter (and ``d_min``) is the cavity. It becomes a
  ``virtual`` child with role ``cavity`` (source ``intensity_cavity``), so Step 6
  measures it like any other cavity. Particles themselves are not changed. Set
  on Yash's development TEM labels (Xiong 2017), never on the 27 panels.

v6 amendment (switch ``dim_unsure.enabled``; false restores v5 exactly):
- R-DIM: a root that would be R-PARTICLE but is dim (``pl`` below
  ``dim_unsure.pl_max``), that SAM itself was unsure of (predicted IoU below
  ``dim_unsure.pred_iou_max``) and that sits on open ground (at least
  ``dim_unsure.ring_free_min`` of its ring free of other masks) is
  ``background``; its children are re-rooted. All three must hold. Aimed at faint
  substrate bumps on lab SEM images; the isolation test spares shadowed particles
  low in a dense pile, which are dim too. Tuned on the labelled outlines
  (background reported as a particle is worse than a missed particle).
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import math

import numpy as np
import pandas as pd
from scipy import ndimage
from skimage import morphology
from skimage.filters import gaussian, sobel
from skimage.segmentation import find_boundaries

from . import graph as graph_mod
from . import io as lnp_io
from . import proposals as proposals_mod

# v4 virtual parents: Step-2 source and rule ids.
SYNTH_SOURCE = "synth_bg_hole"
SYNTH_AGG_RULE = "R-SYNTH-AGG"
SYNTH_DROP_RULE = "R-SYNTH-DROP"
# v8 cavities found from intensity inside a particle.
LIGHT_SOURCE = "intensity_cavity"
LIGHT_RULE = "C-CAVITY-LIGHT"

# Literal values from the spec text (not tunable thresholds).
_BG_DILATE_PX = 2  # 8.1 step 2: dilate the union of representatives by 2 px
_MIN_D_PX = 3.0  # 8.1 step 5: d_min is never below 3 px
_N_SECTORS = 12  # 8.2: ring_std over 12 equal angular sectors
_SHELL_DILATE_PX = 1  # 8.4: rho_shell subtracts the children dilated by 1 px
_RHO_EPS = 1e-3  # guard against mu_p == mu_bg (division by zero in rho)

_CONTAINER_ROLES = ("particle", "aggregate")
# v5 verifier rule ids.
V_PARTICLE, V_BG, V_CLUSTER = "V-PARTICLE", "V-BG", "V-CLUSTER"
V_CHILD_PARTICLE, V_CHILD_BG = "V-CHILD-PARTICLE", "V-CHILD-BG"
# A child covering at least half its parent's area (diameter ratio >= sqrt(0.5)) is the same
# object outlined twice, not a second particle: the verifier never promotes it.
V_TWIN_R = math.sqrt(0.5)
_DROPPED_ROOT_ROLES = ("background", "bg_patch", "speck", "gap", "rejected")
_NESTING_ROLES = ("cavity", "core", "orphan")

ROLES = (
    "particle", "cavity", "core", "spot", "merged", "aggregate", "orphan", "gap",
    "bg_patch", "background", "speck", "rejected", "unresolved", "duplicate",
)


@dataclass
class ResolveResult:
    """Step-4 products for one panel.

    ``nodes`` holds every Step-3 node (duplicates included) as shallow copies
    with ``role``, ``rule_id`` and the 8.2 values added. ``parent``/``children``
    describe the resolved tree; ``graph_parent`` keeps the Step-3 parent.
    ``panel`` holds the 8.1 statistics, panel flags and role counts. ``log``
    lists every C-UNRESOLVED case.
    """

    nodes: list
    panel: dict
    log: list


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #
def _window(bbox, pad, shape):
    """Crop window ``(y0, y1, x0, x1)`` around an ``(x0, y0, x1, y1)`` bbox."""
    x0, y0, x1, y1 = bbox
    H, W = shape
    return max(0, y0 - pad), min(H, y1 + pad), max(0, x0 - pad), min(W, x1 + pad)


class _BoxIndex:
    """Vectorized bbox-overlap lookup over the representatives."""

    def __init__(self, nodes):
        self.nodes = nodes
        boxes = np.array([n["bbox"] for n in nodes], dtype=np.int64).reshape(-1, 4)
        self.x0, self.y0, self.x1, self.y1 = boxes.T

    def overlapping(self, win):
        y0, y1, x0, x1 = win
        hit = (self.x0 < x1) & (self.x1 > x0) & (self.y0 < y1) & (self.y1 > y0)
        return [self.nodes[i] for i in np.flatnonzero(hit)]


def _union_crop(nodes, win):
    y0, y1, x0, x1 = win
    out = np.zeros((y1 - y0, x1 - x0), dtype=bool)
    for n in nodes:
        out |= n["filled"][y0:y1, x0:x1]
    return out


def _is_set(value):
    return value is not None and not (isinstance(value, float) and math.isnan(value))


# --------------------------------------------------------------------------- #
# 8.1 Panel statistics
# --------------------------------------------------------------------------- #
# Step-3 fields that run_graph sets; dropped before the graph is rebuilt.
_GRAPH_FIELDS = (
    "representative_id", "is_representative", "parent", "children", "adjacent",
    "coverage", "role",
)


def frame_particles(nodes, gray, content_mask, modality, rcfg):
    """v3 F (8.1 step 0): ids of ``bg_candidate`` masks that are one frame-filling particle.

    Step 2 flags ``bg_candidate`` by size and edge contact only, so a close-up
    particle that fills the frame qualifies. It is a particle when it is round
    and solid (the ``large_round`` thresholds) and its own pixels lie on the
    particle side of the content outside it. A real background mask fails one
    test: hole-filled it is a near-rectangle (round, solid) but on the
    background side, or it is irregular.
    """
    if not rcfg.get("frame_particle", False):
        return []
    polarity = int(rcfg["polarity_prior"][modality])
    big = rcfg["large_round"]
    found = []
    for n in nodes:
        if not n["bg_candidate"] or not n.get("is_representative", True):
            continue
        if n["circularity"] < big["circularity"] or n["solidity"] < big["solidity"]:
            continue
        own = np.asarray(n.get("mask", n["filled"]), dtype=bool) & content_mask
        rest = content_mask & ~n["filled"]
        if own.any() and rest.any() and polarity * (gray[own].mean() - gray[rest].mean()) > 0:
            found.append(n["node_id"])
    return found


def _regraph_without_bg_flag(graph_result, node_ids, cfg):
    """Rebuild the Step-3 graph with ``bg_candidate`` cleared on ``node_ids``."""
    nodes = []
    for n in graph_result.nodes:
        node = {k: v for k, v in n.items() if k not in _GRAPH_FIELDS}
        if node["node_id"] in node_ids:
            node["bg_candidate"] = False
        nodes.append(node)
    return graph_mod.run_graph(nodes, cfg)


def bg_hole_nodes(reps, gray, content_mask, first_id):
    """v4: one virtual node per hole in the unfilled mask of each ``bg_candidate``.

    A hole is an 8-connected component (as in 6.2.1) of
    ``fill(mask) & ~mask & content_mask``; its outline is the hole,
    hole-filled. Features follow 6.3 on the filled
    outline. It has no SAM scores, so ``predicted_iou``, ``stability_score``
    and ``quality`` are NaN. ``binary_fill_holes`` only closes regions the mask
    encloses, so a hole never reaches the content-box edge and the full panel
    stands in for the content box in ``touches_border``.
    """
    bg = sorted((n for n in reps if n["bg_candidate"]), key=lambda n: n["node_id"])
    if not bg:
        return []
    gradient = sobel(gaussian(gray, sigma=1, preserve_range=True))
    gradient_scale = float(np.percentile(gradient[content_mask], 95))
    height, width = gray.shape
    found = []
    for n in bg:
        own = np.asarray(n.get("mask", n["filled"]), dtype=bool)
        holes = ndimage.binary_fill_holes(own) & ~own
        clipped = holes & ~content_mask  # hole pixels under removed furniture
        labels, count = ndimage.label(holes & content_mask, structure=proposals_mod._EIGHT_CONNECTED)
        for k in range(1, count + 1):
            hole = labels == k
            filled = ndimage.binary_fill_holes(hole)
            excl_overlap = float((filled & ~content_mask).sum() / filled.sum())
            # 8.5: an outline that runs along clipped pixels borders the exclusion.
            touches_exclusion = excl_overlap > 0.0 or bool(
                (ndimage.binary_dilation(filled, structure=proposals_mod._EIGHT_CONNECTED) & clipped).any()
            )
            node = {
                "node_id": first_id + len(found),
                "sam_annotation_id": -1,
                "piece_index": 0,
                "mask": hole,
                "filled": filled,
                "predicted_iou": math.nan,
                "stability_score": math.nan,
                "point_coords": [],
                "source": SYNTH_SOURCE,
                "virtual": True,
                "synth_from": n["node_id"],
                "rle": lnp_io.encode_rle(hole),
                "filled_rle": lnp_io.encode_rle(filled),
                "n_holes": proposals_mod._hole_count(hole, filled),
                "excl_overlap": excl_overlap,
                "touches_exclusion": touches_exclusion,
                "bg_candidate": False,
            }
            proposals_mod._node_features(node, gray, gradient, gradient_scale, (0, 0, width, height))
            node.pop("_edge_hits")
            found.append(node)
    return found


def insert_synth_parents(graph_result, reps, gray, content_mask, cfg):
    """v4: add the background holes of ``reps`` to the graph as virtual parents.

    Returns the rebuilt graph and its counts for resolve.json. A virtual node
    is only ever a root, so a hole that the rebuilt graph puts inside another
    mask (7.3: a SAM mask, or a larger hole of another background mask) is not
    inserted; that mask already encloses it.
    """
    first_id = max((n["node_id"] for n in graph_result.nodes), default=-1) + 1
    holes = bg_hole_nodes(reps, gray, content_mask, first_id)
    rebuilt = graph_mod.add_virtual_nodes(graph_result, holes, cfg)
    enclosed = {n["node_id"] for n in rebuilt.nodes if n.get("virtual") and n["parent"] is not None}
    if enclosed:
        rebuilt = graph_mod.add_virtual_nodes(
            graph_result, [v for v in holes if v["node_id"] not in enclosed], cfg
        )
    counts = {"n_bg_holes": len(holes), "n_enclosed": len(enclosed),
              "n_virtual": len(holes) - len(enclosed)}
    return rebuilt, counts


def _select_seeds(reps, seed_cfg, content_area):
    return [
        n
        for n in reps
        if n["parent"] is None
        and not n["bg_candidate"]
        and not n["touches_border"]
        and n["solidity"] >= seed_cfg["solidity"]
        and n["circularity"] >= seed_cfg["circularity"]
        and n["quality"] >= seed_cfg["quality"]
        and n["eqdiam"] >= seed_cfg["min_d_px"]
        and n["area"] <= seed_cfg["max_area_frac"] * content_area
    ]


def panel_statistics(reps, gray, content_mask, modality, nm_per_px, rcfg):
    """Spec 8.1: seeds, ``mu_bg``, ``mu_p``, ``d_ref`` and ``d_min``.

    ``mu_bg`` is computed before the seeds because v3 A filters seeds by which
    side of the background they lie on; ``mu_bg`` itself never uses seeds.
    """
    content_area = int(content_mask.sum())
    polarity = int(rcfg["polarity_prior"][modality])
    flags = []

    # Background: content not within 2 px of any non-background representative.
    covered = np.zeros(gray.shape, dtype=bool)
    for n in reps:
        if not n["bg_candidate"]:
            covered |= n["filled"]
    if covered.any():
        covered = ndimage.distance_transform_edt(~covered) <= _BG_DILATE_PX
    free = content_mask & ~covered
    content_gray = gray[content_mask]
    if free.sum() >= rcfg["dense_bg_min_frac"] * content_area:
        mu_bg = float(np.median(gray[free]))
        bg_mode = "free"
    else:
        mu_bg = float(np.percentile(content_gray, 10 if polarity > 0 else 90))
        bg_mode = "dense"
        flags.append("DENSE_PANEL")

    def on_particle_side(nodes):
        # v3 A: a seed must be on the polarity_prior side of the background.
        if not rcfg.get("seed_polarity_check", False):
            return nodes
        return [n for n in nodes if polarity * (float(gray[n["filled"]].mean()) - mu_bg) > 0]

    seeds = on_particle_side(_select_seeds(reps, rcfg["seed"], content_area))
    seed_mode = "strict"
    if len(seeds) < rcfg["seed"]["min_count"]:
        relaxed = {**rcfg["seed"], **rcfg["seed_relaxed"]}
        seeds = on_particle_side(_select_seeds(reps, relaxed, content_area))
        seed_mode = "relaxed"
        flags.append("SEEDS_RELAXED")

    if seeds:
        mu_p = float(np.median([float(gray[n["filled"]].mean()) for n in seeds]))
    else:
        mu_p = float(np.percentile(content_gray, 90 if polarity > 0 else 10))
        flags.append("NO_SEEDS")

    if abs(mu_p - mu_bg) < _RHO_EPS:
        mu_p = mu_bg + polarity * _RHO_EPS
        flags.append("DEGENERATE_CONTRAST")
    elif np.sign(mu_p - mu_bg) != polarity:
        # Diagnostic only: seeds are on the unexpected side of the background.
        flags.append("POLARITY_MISMATCH")

    d_ref = float(np.median([n["eqdiam"] for n in seeds])) if seeds else None
    if _is_set(nm_per_px) and nm_per_px > 0:
        d_min = rcfg["min_particle_nm"] / float(nm_per_px)
        d_min_source = "calibrated"
    elif d_ref is not None:
        d_min = rcfg["speck_rel_d"] * d_ref
        d_min_source = "relative"
    else:
        d_min = _MIN_D_PX
        d_min_source = "floor"
        flags.append("NO_D_REF")
    d_min = max(_MIN_D_PX, float(d_min))

    return {
        "modality": modality,
        "polarity": polarity,
        "content_area": content_area,
        "seed_mode": seed_mode,
        "seed_ids": sorted(n["node_id"] for n in seeds),
        "n_seeds": len(seeds),
        "bg_mode": bg_mode,
        "mu_bg": mu_bg,
        "mu_p": mu_p,
        "d_ref": d_ref,
        "d_min": d_min,
        "d_min_source": d_min_source,
        "nm_per_px": float(nm_per_px) if _is_set(nm_per_px) else None,
        "flags": flags,
    }


# --------------------------------------------------------------------------- #
# 8.2 Per-node values
# --------------------------------------------------------------------------- #
def _tree_relatives(reps):
    """Graph ancestors and descendants of each representative (8.2 contact)."""
    by_id = {n["node_id"]: n for n in reps}
    relatives = {nid: set() for nid in by_id}
    for nid, node in by_id.items():
        parent = node["parent"]
        while parent is not None:
            relatives[nid].add(parent)
            relatives[parent].add(nid)
            parent = by_id[parent]["parent"]
    return relatives


def node_values(reps, gray, content_mask, stats, rcfg, adjacent_px):
    """Spec 8.2: add ``rho_in``, ``rho_rim``, ``pl``, ring values and ``contact``."""
    mu_bg, mu_p = stats["mu_bg"], stats["mu_p"]

    def rho(pixels):
        return float((pixels.mean() - mu_bg) / (mu_p - mu_bg)) if pixels.size else math.nan

    # v4: virtual outlines are not observations; they never enter another
    # node's ring or contact.
    observed = [n for n in reps if not n.get("virtual", False)]
    index = _BoxIndex(observed)
    non_bg = _BoxIndex([n for n in observed if not n["bg_candidate"]])
    windows = {}

    for n in reps:
        half = n["eqdiam"] / 2.0
        ring_w = max(2.0, rcfg["ring_width_frac"] * half)
        pad = int(math.ceil(max(ring_w, adjacent_px))) + 1
        win = _window(n["bbox"], pad, gray.shape)
        windows[n["node_id"]] = win
        y0, y1, x0, x1 = win
        filled = n["filled"][y0:y1, x0:x1]
        g = gray[y0:y1, x0:x1]

        n["rho_in"] = rho(g[filled])
        depth = ndimage.distance_transform_edt(filled)
        rim = filled & (depth <= max(1.0, rcfg["rim_band_frac"] * half))
        n["rho_rim"] = rho(g[rim])
        n["pl"] = float(np.nanmax([n["rho_in"], n["rho_rim"]]))

        # Ring 1..ring_w px outside the mask, inside content_mask.
        dist_out = ndimage.distance_transform_edt(~filled)
        ring = (dist_out >= 1) & (dist_out <= ring_w) & content_mask[y0:y1, x0:x1]
        others = [m for m in non_bg.overlapping(win) if m["node_id"] != n["node_id"]]
        ring_free = ring & ~_union_crop(others, win)
        n["ring_free_frac"] = float(ring_free.sum() / ring.sum()) if ring.any() else 0.0
        n["ring_rho"] = rho(g[ring_free])

        # ring_std: std of rho over 12 angular sectors (empty sectors skipped).
        rr, cc = np.nonzero(ring_free)
        if rr.size:
            cy, cx = n["centroid"]
            angle = np.arctan2(rr + y0 - cy, cc + x0 - cx)
            sector = np.minimum(
                ((angle + math.pi) / (2 * math.pi) * _N_SECTORS).astype(int), _N_SECTORS - 1
            )
            values = g[rr, cc]
            sector_rho = [rho(values[sector == k]) for k in range(_N_SECTORS) if (sector == k).any()]
            n["ring_std"] = float(np.std(sector_rho)) if len(sector_rho) >= 2 else math.nan
        else:
            n["ring_std"] = math.nan

    # contact needs every node's pl, so it is a second pass.
    relatives = _tree_relatives(reps)
    for n in reps:
        win = windows[n["node_id"]]
        y0, y1, x0, x1 = win
        filled = n["filled"][y0:y1, x0:x1]
        boundary = find_boundaries(filled, mode="inner") & filled
        neighbours = [
            m
            for m in index.overlapping(win)
            if m["node_id"] != n["node_id"]
            and m["node_id"] not in relatives[n["node_id"]]
            and m["pl"] >= rcfg["rho_particle_min"]
        ]
        near = _union_crop(neighbours, win)
        if near.any() and boundary.any():
            dist = ndimage.distance_transform_edt(~near)
            n["contact"] = float((dist[boundary] <= adjacent_px).mean())
        else:
            n["contact"] = 0.0


# --------------------------------------------------------------------------- #
# 8.3-8.4 Rules
# --------------------------------------------------------------------------- #
def root_rule(n, stats, rcfg):
    """Spec 8.3 root table; the first matching rule wins. Returns (role, rule_id)."""
    content_area = stats["content_area"]
    orphan, part = rcfg["orphan"], rcfg["particle"]
    if n["bg_candidate"] and n["rho_in"] <= rcfg["rho_bg_max"]:
        return "background", "R-BG"
    if is_frame_background(n, content_area, rcfg):
        return "background", "R-BG-FRAME"  # v7
    if n["eqdiam"] < stats["d_min"]:
        return "speck", "R-SPECK"
    if (
        n["circularity"] >= orphan["circularity"]
        and n["ring_free_frac"] >= orphan["ring_free_min"]
        and n["ring_rho"] >= orphan["ring_rho_min"]
        and n["ring_std"] <= orphan["ring_std_max"]
    ):
        return "orphan", "R-ORPHAN"
    # R-GAP keeps rho_in: a gap's outline borrows its neighbours' edges, so its
    # rim looks particle-like. v3 B applies to R-BGPATCH only.
    if n["rho_in"] <= rcfg["rho_bg_max"] and n["contact"] >= rcfg["gap_contact_min"]:
        return "gap", "R-GAP"
    if n[rcfg.get("bg_rules_use", "rho_in")] <= rcfg["rho_bg_max"]:
        return "bg_patch", "R-BGPATCH"
    if n["pl"] >= rcfg["rho_particle_min"]:
        if n["area"] > part["max_area_frac"] * content_area:
            big = rcfg.get("large_round", {})
            if (
                big.get("enabled", False)
                and n["circularity"] >= big["circularity"]
                and n["solidity"] >= big["solidity"]
            ):
                return "particle", "R-PARTICLE-LARGE"  # v3 D
            return "aggregate", "R-LARGE"
        if n["edge_contrast"] >= part["edge_min"] and n["quality"] >= part["quality_min"]:
            if dim_and_unsure(n, rcfg):
                return "background", "R-DIM"  # v6
            return "particle", "R-PARTICLE"
    return "rejected", "R-REJECT"


def is_frame_background(n, content_area, rcfg):
    """v7 R-BG-FRAME: a Step-2 background candidate that touches the panel border and covers
    more than ``bg_frame.area_frac`` of the content is the substrate itself, whatever its
    contrast. On textured lab SEM substrate its mean sits on the particle side of mu_bg, so
    R-BG missed it and R-LARGE reported the whole background as one aggregate."""
    rule = rcfg.get("bg_frame") or {}
    if not rule.get("enabled", False):
        return False
    return (bool(n["bg_candidate"]) and bool(n.get("touches_border", False))
            and n["area"] > float(rule["area_frac"]) * content_area)


def dim_and_unsure(n, rcfg):
    """v6 R-DIM test: dim (``pl`` < ``pl_max``), SAM unsure (predicted IoU < ``pred_iou_max``)
    and isolated (``ring_free_frac`` >= ``ring_free_min``, default 0: no isolation test)."""
    rule = rcfg.get("dim_unsure") or {}
    if not rule.get("enabled", False):
        return False
    return (n["pl"] < rule["pl_max"]
            and n.get("predicted_iou", 1.0) < rule["pred_iou_max"]
            and n.get("ring_free_frac", 1.0) >= rule.get("ring_free_min", 0.0))


def verdict_root_rule(n, verdict, stats):
    """v5 root table: the size floor, then the verifier's call. Returns (role, rule_id)."""
    if n["eqdiam"] < stats["d_min"]:
        return "speck", "R-SPECK"
    if verdict == "particle":
        return "particle", V_PARTICLE
    if verdict == "cluster":
        return "aggregate", V_CLUSTER
    return "background", V_BG


def _inscribed_frac(n):
    """Largest inscribed circle's diameter over ``eqdiam``: 1 for a disc, ~0.7 for a
    half disc cut by the panel border, ~0.4 for a thin sliver."""
    y0, y1, x0, x1 = _window(n["bbox"], 0, n["filled"].shape)
    crop = np.pad(n["filled"][y0:y1, x0:x1], 1)
    return float(2.0 * ndimage.distance_transform_edt(crop).max() / n["eqdiam"]) if n["eqdiam"] > 0 else 0.0


def light_region(p, gray, stats, lcfg, d_min):
    """v8 C-CAVITY-LIGHT: the one region inside ``p`` lighter than its shell.

    ``rho`` (8.1: ``1`` = particle level, ``0`` = background on either modality)
    is smoothed inside the particle. Enclosed means every path from the region to
    the particle outline climbs over darker material: the grayscale hole fill
    of ``rho`` (reconstruction by erosion from the outline) minus ``rho`` is the
    region's depth. A solid sphere on TEM thins toward its edge, so its ``rho``
    only falls outward and no pixel has depth. Pixels at least ``margin`` of the
    particle's dark level (``ref_pct`` percentile) deep are candidates, joined by
    the pixels of an opening (:func:`_open_patch`) on large enough particles.
    Exactly one blob-shaped region (inscribed circle at least
    ``region_min_inscribed`` of its diameter) of at least ``r_min`` of the
    particle (and ``d_min``) is the cavity; with ``single: false`` the largest.

    Returns ``(mask, info)``: a full-panel boolean mask or ``None``, and the
    values behind the decision.
    """
    sigma = max(float(lcfg["sigma_min_px"]), float(lcfg["sigma_frac"]) * p["eqdiam"])
    pad = int(math.ceil(3 * sigma)) + 2
    y0, y1, x0, x1 = _window(p["bbox"], pad, gray.shape)
    smooth = ndimage.gaussian_filter(gray[y0:y1, x0:x1].astype(np.float64), sigma, mode="nearest")
    rho = (smooth - stats["mu_bg"]) / (stats["mu_p"] - stats["mu_bg"])
    f = p["filled"][y0:y1, x0:x1]
    info = {"sigma": sigma, "ref": None, "n_regions": 0, "r": None, "depth": None}
    if f.sum() < 9 or stats["mu_p"] == stats["mu_bg"]:
        return None, info
    ref = float(np.percentile(rho[f], float(lcfg["ref_pct"])))
    info["ref"] = ref
    if not ref > 0:
        return None, info
    # Grayscale hole fill inside the particle: outside pixels are the exit.
    low = float(rho[f].min()) - 1.0
    image = np.where(f, rho, low)
    seed = np.where(f, float(rho[f].max()), low)
    filled = morphology.reconstruction(seed, image, method="erosion")
    depth = np.where(f, filled - rho, 0.0)
    light = depth >= float(lcfg["margin"]) * ref
    if lcfg.get("open_patch", False) and p["eqdiam"] >= float(lcfg["open_min_particle_px"]):
        light |= _open_patch(rho, f, ref, lcfg)
    labels, count = ndimage.label(light, structure=proposals_mod._EIGHT_CONNECTED)
    min_d = max(float(d_min), float(lcfg["r_min"]) * p["eqdiam"])
    max_d = float(lcfg["r_max"]) * p["eqdiam"]
    found = []
    for k in range(1, count + 1):
        region = ndimage.binary_fill_holes(labels == k)
        d = math.sqrt(4.0 * region.sum() / math.pi)
        # A cavity is a blob; edge blur and uneven illumination give thin crescents.
        compact = 2.0 * ndimage.distance_transform_edt(np.pad(region, 1)).max() / d
        if min_d <= d <= max_d and compact >= float(lcfg["region_min_inscribed"]):
            found.append((d, region, float(depth[labels == k].max())))
    info["n_regions"] = len(found)
    if not found or (len(found) > 1 and lcfg.get("single", True)):
        return None, info
    d, region, peak = max(found, key=lambda x: x[0])
    info["r"] = d / p["eqdiam"]
    info["depth"] = peak / ref
    mask = np.zeros(gray.shape, dtype=bool)
    mask[y0:y1, x0:x1] = region
    return mask, info


def _open_patch(rho, f, ref, lcfg):
    """Pixels of a light patch that may reach the outline (an opening seen on TEM).

    A solid sphere is lighter toward its edge all the way round, so the particle's
    own median ``rho`` at each normalized depth (0 at the outline, 1 at the
    deepest point) is what it should look like. A patch at least ``open_margin``
    of the dark level lighter than that, deeper than ``open_t_min`` (the outermost
    pixels are blurred into the background) and not background itself (``rho`` at
    least ``open_rho_min`` of the dark level) is a candidate. Neighbours that
    overlap the particle make it darker, not lighter.
    """
    dist = ndimage.distance_transform_edt(f)
    t = dist / dist.max()
    bins = int(lcfg["profile_bins"])
    idx = np.minimum((t * bins).astype(int), bins - 1)
    expected = np.zeros(bins)
    for b in range(bins):
        vals = rho[f & (idx == b)]
        expected[b] = np.median(vals) if vals.size else np.nan
    residual = np.where(f, expected[idx] - rho, 0.0)
    return (
        f & (t >= float(lcfg["open_t_min"]))
        & (np.nan_to_num(residual) >= float(lcfg["open_margin"]) * ref)
        & (rho >= float(lcfg["open_rho_min"]) * ref)
    )


def add_light_cavities(nodes, gray, stats, rcfg):
    """v8: a virtual ``cavity`` child for each particle with an enclosed light region.

    Only particles without a cavity are tried. Returns the new nodes (already
    linked to their particle); ids continue after the largest existing id.
    """
    lcfg = rcfg["cavity"]["light_region"]
    has_cavity = {n["parent"] for n in nodes if n.get("role") == "cavity"}
    # A cavity needs a convex, compact particle large enough to show a shell around
    # it; merged pairs and masks leaking into gaps are not convex (circularity
    # would also reject spheres cut by the panel border).
    particles = [
        n for n in nodes
        if n.get("role") == "particle" and n["node_id"] not in has_cavity
        and n["eqdiam"] >= float(lcfg["min_particle_px"])
        and n["solidity"] >= float(lcfg["min_solidity"])
        and _inscribed_frac(n) >= float(lcfg["min_inscribed_frac"])
    ]
    if not particles:
        return []
    by_id = {n["node_id"]: n for n in nodes}
    gradient = sobel(gaussian(gray, sigma=1, preserve_range=True))
    gradient_scale = float(np.percentile(gradient, 95))
    height, width = gray.shape
    next_id = max(n["node_id"] for n in nodes) + 1
    found = []
    for p in sorted(particles, key=lambda n: n["node_id"]):
        mask, info = light_region(p, gray, stats, lcfg, stats["d_min"])
        if mask is None:
            continue
        node = {
            "node_id": next_id + len(found),
            "sam_annotation_id": -1,
            "piece_index": 0,
            "mask": mask,
            "filled": mask,
            "predicted_iou": math.nan,
            "stability_score": math.nan,
            "point_coords": [],
            "source": LIGHT_SOURCE,
            "virtual": True,
            "rle": lnp_io.encode_rle(mask),
            "filled_rle": lnp_io.encode_rle(mask),
            "n_holes": 0,
            "excl_overlap": 0.0,
            "touches_exclusion": bool(p.get("touches_exclusion", False)),
            "bg_candidate": False,
        }
        proposals_mod._node_features(node, gray, gradient, gradient_scale, (0, 0, width, height))
        node.pop("_edge_hits")
        (py, px), (cy, cx) = p["centroid"], node["centroid"]
        node.update(
            representative_id=node["node_id"], is_representative=True, parent=p["node_id"],
            graph_parent=None, children=[], adjacent=[], coverage=0.0, frame_particle=False,
            role="cavity", rule_id=LIGHT_RULE, rule_trace=[LIGHT_RULE], subtype=None,
            aggregate_id=None, split_from=None, n_spots=0,
            truncated=bool(p.get("truncated", False)),
            rho_in=float((gray[mask].mean() - stats["mu_bg"]) / (stats["mu_p"] - stats["mu_bg"])),
            r=node["eqdiam"] / p["eqdiam"],
            delta=math.hypot(cy - py, cx - px) / (p["eqdiam"] / 2.0),
            light_ref=info["ref"],
        )
        by_id[p["node_id"]]["children"] = sorted(list(by_id[p["node_id"]]["children"]) + [node["node_id"]])
        found.append(node)
    return found


class _Resolver:
    def __init__(self, reps, gray, stats, rcfg, verdicts=None):
        self.verdicts = verdicts
        self.by_id = {n["node_id"]: n for n in reps}
        self.gray = gray
        self.stats = stats
        self.rcfg = rcfg
        self.log = []
        self.kids = {nid: [] for nid in self.by_id}
        for n in reps:
            n["graph_parent"] = n["parent"]
            n["role"] = None
            n["rule_id"] = None
            n["subtype"] = None
            n["aggregate_id"] = None
            n["split_from"] = None
            n["n_spots"] = 0
            n["rule_trace"] = []
            if n["parent"] is not None:
                self.kids[n["parent"]].append(n["node_id"])
        self.queue = deque(sorted(nid for nid, n in self.by_id.items() if n["parent"] is None))

    def rho(self, pixels):
        mu_bg, mu_p = self.stats["mu_bg"], self.stats["mu_p"]
        return float((pixels.mean() - mu_bg) / (mu_p - mu_bg)) if pixels.size else math.nan

    def verdict(self, n):
        """The verifier's call for ``n``, or ``None`` (verifier off, or a virtual node)."""
        if self.verdicts is None:
            return None
        return self.verdicts.get(n["node_id"])

    def plike(self, n):
        v = self.verdict(n)
        if v is not None:
            return v == "particle"
        return n["pl"] >= self.rcfg["rho_particle_min"]

    def set_role(self, n, role, rule_id):
        n["role"] = role
        n["rule_id"] = rule_id
        n["rule_trace"].append(rule_id)

    # ---- roots --------------------------------------------------------------
    def run(self):
        while self.queue:
            n = self.by_id[self.queue.popleft()]
            n["parent"] = None
            if n.get("virtual", False):
                self.type_virtual(n)  # v4: skips 8.3
                continue
            v = self.verdict(n)
            if v is not None:
                role, rule_id = verdict_root_rule(n, v, self.stats)
            else:
                role, rule_id = root_rule(n, self.stats, self.rcfg)
            if role == "orphan":
                n["subtype"] = "cavity" if n["rho_in"] < self.rcfg["rho_particle_min"] else "core"
            self.set_role(n, role, rule_id)
            if role in _CONTAINER_ROLES:
                self.type_children(n)
            elif role == "orphan":
                self.nested_spots(n, owner=n)
            elif role in _DROPPED_ROOT_ROLES:
                # Re-rooting: a root has no particle/aggregate ancestor, so its
                # children become roots and are typed with the 8.3 table.
                for cid in self.kids[n["node_id"]]:
                    self.queue.append(cid)
                self.kids[n["node_id"]] = []

    # ---- children -----------------------------------------------------------
    def geometry(self, p, c):
        r = c["eqdiam"] / p["eqdiam"]
        (py, px), (cy, cx) = p["centroid"], c["centroid"]
        delta = math.hypot(cy - py, cx - px) / (p["eqdiam"] / 2.0)
        return r, delta

    def coverage(self, p, children):
        y0, y1, x0, x1 = _window(p["bbox"], 0, p["filled"].shape)
        union = _union_crop(children, (y0, y1, x0, x1)) & p["filled"][y0:y1, x0:x1]
        return float(union.sum() / p["area"])

    def rho_shell(self, p, children):
        pad = _SHELL_DILATE_PX + 1
        win = _window(p["bbox"], pad, p["filled"].shape)
        y0, y1, x0, x1 = win
        inner = _union_crop(children, win)
        if inner.any():
            inner = ndimage.distance_transform_edt(~inner) <= _SHELL_DILATE_PX
        shell = p["filled"][y0:y1, x0:x1] & ~inner
        return self.rho(self.gray[y0:y1, x0:x1][shell])

    def group(self, p, children):
        """8.4 group of ``p``'s children: ``(members, group, coverage)``."""
        for c in children:
            c["r"], c["delta"] = self.geometry(p, c)

        members = [c for c in children if self.plike(c)]
        if self.rcfg.get("group_members_only", False):
            # v3 C: the group rules see only particle-sized, particle-like
            # children. A gap enclosed by a merged outline, or a speck, neither
            # counts toward C-SPLIT/C-AGG nor blocks them.
            members = [c for c in members if c["eqdiam"] >= self.stats["d_min"]]
            group = members
        else:
            group = children
        cov = self.coverage(p, group) if group else 0.0
        p["coverage"] = cov
        return members, group, cov

    def c_agg(self, members, cov):
        agg = self.rcfg["aggregate"]
        return len(members) >= agg["min_children"] and cov >= agg["coverage_min"]

    def aggregate(self, p, children, members, rule_id, member_rule="C-AGG"):
        """C-AGG: ``p`` -> aggregate, its members -> particles. Returns the other children."""
        self.set_role(p, "aggregate", rule_id)
        for c in members:
            self.set_role(c, "particle", member_rule)
            c["aggregate_id"] = p["node_id"]
        for c in members:
            self.type_children(c)
        return [c for c in children if c not in members]

    def type_virtual(self, v):
        """v4: a virtual parent is typed by C-AGG alone (no 8.3, no C-SPLIT).

        Otherwise it is dropped and its children become roots (8.3 re-rooting).
        """
        vid = v["node_id"]
        children = [self.by_id[c] for c in self.kids[vid]]
        members, _, cov = self.group(v, children)
        if self.c_agg(members, cov):
            self.type_each_child(v, self.aggregate(v, children, members, SYNTH_AGG_RULE))
            return
        self.set_role(v, "rejected", SYNTH_DROP_RULE)
        for c in children:
            c["r"] = c["delta"] = None  # measured against the dropped outline
            self.queue.append(c["node_id"])
        self.kids[vid] = []

    def type_children(self, p):
        """Spec 8.4 on a particle or aggregate ``p``: group rules, then each child."""
        pid = p["node_id"]
        children = [self.by_id[c] for c in self.kids[pid]]
        if not children:
            return
        split = self.rcfg["split"]
        members, group, cov = self.group(p, children)

        # C-SPLIT: the parent was 2-3 touching particles merged into one mask.
        if (
            2 <= len(group) <= split["max_children"]
            and all(self.plike(c) and c["r"] >= split["r_min"] for c in group)
            and cov >= split["coverage_min"]
        ):
            self.set_role(p, "merged", "C-SPLIT")
            for c in children:
                c["parent"] = None
                c["r"] = c["delta"] = None  # measured against the merged mask
                c["split_from"] = pid
                c["aggregate_id"] = p["aggregate_id"]
                self.queue.append(c["node_id"])
            self.kids[pid] = []
            return

        remaining = children
        if p["rule_id"] == V_CLUSTER:
            # v5: the verifier called p a cluster; every particle child is a member.
            if members:
                remaining = self.aggregate(p, children, members, V_CLUSTER, member_rule=V_CLUSTER)
        # C-AGG: many particle-like children covering enough of the parent.
        elif self.c_agg(members, cov):
            remaining = self.aggregate(p, children, members, "C-AGG")

        self.type_each_child(p, remaining)

    def dominant(self, p, pool):
        if not pool:
            return None
        largest = max(pool, key=lambda c: (c["area"], -c["node_id"]))
        others_small = all(
            c["eqdiam"] / p["eqdiam"] <= self.rcfg["spot_r_max"]
            for c in pool
            if c is not largest
        )
        return largest["node_id"] if others_small else None

    def single_hole(self):
        return self.rcfg["cavity"].get("rule", "size") == "single_hole"

    def is_hole(self, c, rho_shell):
        """A hole: background-dark (not particle-like) and clearly darker than the shell.

        The absolute test keeps SEM edge brightening (a solid sphere's centre is
        darker than its bright rim but still particle-bright) from reading as a hole.
        """
        return (
            c["rho_in"] < self.rcfg["rho_particle_min"]
            and c["rho_in"] <= rho_shell - self.rcfg["cavity"]["rho_margin"]
        )

    def hole_cavity(self, children, rho_shell):
        """v3 E: the cavity is the one hole near the centre, else ``None``.

        SAM often outlines one hole with several overlapping masks, so
        overlapping hole masks form one hole; the largest mask represents it.
        Two or more separate holes mean no cavity. v8 (``centre_rule: false``):
        the hole may sit anywhere inside the particle.
        """
        cav = self.rcfg["cavity"]
        # Speck-sized hole-like children are noise: spots, not a second hole.
        holes = [
            c for c in children
            if self.is_hole(c, rho_shell) and c["eqdiam"] >= self.stats["d_min"]
        ]
        groups = []
        for c in sorted(holes, key=lambda c: -c["area"]):
            hit = [g for g in groups if any((c["filled"] & h["filled"]).any() for h in g)]
            merged = [c] + [h for g in hit for h in g]
            groups = [g for g in groups if g not in hit] + [merged]
        if len(groups) != 1:
            return None
        h = max(groups[0], key=lambda c: (c["area"], -c["node_id"]))
        placed = h["delta"] <= cav["delta_max"] if cav.get("centre_rule", True) else True
        if placed and h["r"] <= cav["r_max"]:
            return h["node_id"]
        return None

    def child_rule(self, p, c, is_dominant, rho_shell, cavity_id=None):
        """Spec 8.4 per-child table; the first matching rule wins."""
        cav, st = self.rcfg["cavity"], self.rcfg["stacked"]
        r, delta = c["r"], c["delta"]
        if self.single_hole():
            if c["node_id"] == cavity_id:
                return "cavity", "C-CAVITY"
            if self.is_hole(c, rho_shell):
                return "spot", "C-HOLE-SPOT"
        if is_dominant and cav["r_min"] <= r <= cav["r_max"] and delta <= cav["delta_max"]:
            if not self.single_hole() and c["rho_in"] <= rho_shell - cav["rho_margin"]:
                return "cavity", "C-CAVITY"
            if c["rho_in"] >= rho_shell + cav["rho_margin"]:
                return "core", "C-CORE"
        if (
            r >= st["r_min"]
            and delta > st["delta_min"]
            and c["circularity"] >= st["circularity"]
            and c["rho_in"] >= rho_shell - st["rho_tol"]
        ):
            return "particle", "C-STACKED"
        if r < self.rcfg["spot_r_max"]:
            return "spot", "C-SPOT"
        return "unresolved", "C-UNRESOLVED"

    def type_each_child(self, p, remaining):
        pid = p["node_id"]
        if not remaining:
            return
        rho_shell = self.rho_shell(p, [self.by_id[c] for c in self.kids[pid]])
        p["rho_shell"] = rho_shell
        pool = list(remaining)
        pending = list(remaining)
        for c in pending:
            c["r"], c["delta"] = self.geometry(p, c)
        # The cavity is chosen once, from the direct children (v3 E); masks that
        # move up later are never a second cavity.
        cavity_id = self.hole_cavity(pending, rho_shell) if self.single_hole() else None
        while pending:
            dominant_id = self.dominant(p, pool)
            moved = []
            for c in pending:
                c["r"], c["delta"] = self.geometry(p, c)
                role, rule_id = self.child_rule(
                    p, c, c["node_id"] == dominant_id, rho_shell, cavity_id
                )
                role, rule_id = self.verdict_child(c, role, rule_id)
                self.set_role(c, role, rule_id)
                if role in ("cavity", "core"):
                    self.nested_spots(c, owner=p)
                elif role == "particle":  # C-STACKED or V-CHILD-PARTICLE
                    if p["role"] == "aggregate":
                        c["aggregate_id"] = pid
                    self.type_children(c)
                elif role == "aggregate":  # v5: a cluster inside p
                    self.type_children(c)
                else:  # spot, unresolved or rejected: dropped; its children move up to p
                    if role == "spot":
                        p["n_spots"] += 1
                    elif role == "unresolved":
                        self.log.append(
                            f"C-UNRESOLVED node {c['node_id']} under {pid}: "
                            f"r={c['r']:.2f}, delta={c['delta']:.2f}, "
                            f"rho_in={c['rho_in']:.2f}, rho_shell={rho_shell:.2f}"
                        )
                    for gid in self.kids[c["node_id"]]:
                        g = self.by_id[gid]
                        g["parent"] = pid
                        self.kids[pid].append(gid)
                        moved.append(g)
                    self.kids[c["node_id"]] = []
            pool.extend(moved)
            pending = moved

    def verdict_child(self, c, role, rule_id):
        """v5: the verifier's call can overrule a per-child rule that keeps or drops a mask.

        Cavity and core are left alone: hollow and core detection stay with the rules.
        """
        v = self.verdict(c)
        if v is None or role in ("cavity", "core"):
            return role, rule_id
        if role in ("spot", "unresolved"):
            separate = c["eqdiam"] >= self.stats["d_min"] and c["r"] is not None and c["r"] < V_TWIN_R
            if v == "particle" and separate:
                return "particle", V_CHILD_PARTICLE
            if v == "cluster" and separate:
                return "aggregate", V_CLUSTER
        elif role == "particle" and v == "background":
            return "rejected", V_CHILD_BG
        return role, rule_id

    def nested_spots(self, n, owner):
        """Children (and deeper descendants) of a cavity, core or orphan are spots."""
        stack = list(self.kids[n["node_id"]])
        while stack:
            d = self.by_id[stack.pop()]
            self.set_role(d, "spot", "C-SPOT-NESTED")
            owner["n_spots"] += 1
            stack.extend(self.kids[d["node_id"]])

    # ---- 8.5 ----------------------------------------------------------------
    def edge_flags(self):
        for n in self.by_id.values():
            n["truncated"] = bool(n["role"] == "particle" and n["touches_border"])
            n["touches_exclusion"] = bool(n.get("touches_exclusion", False))
        for p in self.by_id.values():
            if p["role"] != "particle":
                continue
            stack = list(self.kids[p["node_id"]])
            while stack:
                d = self.by_id[stack.pop()]
                if d["role"] not in ("cavity", "core", "spot"):
                    continue
                d["truncated"] = d["truncated"] or p["truncated"]
                d["touches_exclusion"] = d["touches_exclusion"] or p["touches_exclusion"]
                stack.extend(self.kids[d["node_id"]])

    def finish(self):
        for n in self.by_id.values():
            if n["role"] is None:  # defensive: keep, never drop silently (4.4)
                self.set_role(n, "unresolved", "C-UNRESOLVED")
                self.log.append(f"node {n['node_id']} was not reached by any rule")
            if n["role"] != "particle":
                n["aggregate_id"] = None
            n["children"] = sorted(self.kids[n["node_id"]])
        self.edge_flags()


# --------------------------------------------------------------------------- #
# Entry point
# --------------------------------------------------------------------------- #
def run_resolve(graph_result, gray, content_mask, modality, nm_per_px, cfg, verdicts=None):
    """Resolve one panel (spec 8). Returns a :class:`ResolveResult`.

    ``gray`` and ``content_mask`` are full-panel arrays (``content_mask`` =
    content box minus the Step-1 exclusion, spec 5.6). ``nm_per_px`` is
    ``None``/NaN when uncalibrated; it only sets ``d_min`` (8.1 step 5).
    ``verdicts`` (v5) maps representative node ids to the verifier's call
    (``particle``, ``cluster`` or ``background``); ``None`` keeps the v4 rules.
    """
    rcfg = cfg["resolve"]
    adjacent_px = float(cfg["graph"]["adjacent_px"])
    gray = np.asarray(gray, dtype=np.float32)
    content_mask = np.asarray(content_mask, dtype=bool)
    if modality not in rcfg["polarity_prior"]:
        raise ValueError(f"modality must be one of {list(rcfg['polarity_prior'])}, got {modality!r}")

    # v3 F: a frame-filling particle is not background. bg_candidate masks are
    # never parents (7.3), so the graph is rebuilt to let it parent its pore.
    frame_ids = frame_particles(graph_result.nodes, gray, content_mask, modality, rcfg)
    if frame_ids:
        graph_result = _regraph_without_bg_flag(graph_result, set(frame_ids), cfg)

    nodes, reps = _working_nodes(graph_result, frame_ids)
    stats = panel_statistics(reps, gray, content_mask, modality, nm_per_px, rcfg)
    if frame_ids:
        stats["flags"].append("FRAME_PARTICLE")

    # v4: background holes become virtual parents after 8.1, whose statistics
    # stay as computed on the original graph.
    synth = None
    if rcfg.get("synth_parents", False):
        graph_result, synth = insert_synth_parents(graph_result, reps, gray, content_mask, cfg)
        nodes, reps = _working_nodes(graph_result, frame_ids)
        for n in nodes:
            n["virtual"] = bool(n.get("virtual", False))
    log = []
    if reps:
        node_values(reps, gray, content_mask, stats, rcfg, adjacent_px)
        resolver = _Resolver(reps, gray, stats, rcfg, verdicts=verdicts)
        resolver.run()
        resolver.finish()
        log = resolver.log
        lcfg = rcfg["cavity"].get("light_region", {})
        if lcfg.get("enabled", False) and modality in lcfg.get("modalities", []):
            light = add_light_cavities(nodes, gray, stats, rcfg)
            nodes.extend(light)
            stats["n_light_cavities"] = len(light)

    counts = {role: 0 for role in ROLES}
    for n in nodes:
        counts[n["role"]] += 1
    stats["role_counts"] = counts
    stats["verifier"] = verdicts is not None
    stats["n_truncated"] = sum(n.get("truncated", False) for n in reps if n["role"] == "particle")
    stats["n_touches_exclusion"] = sum(
        n["touches_exclusion"] for n in reps if n["role"] == "particle"
    )
    if synth is not None:
        synth["n_synth_agg"] = sum(n["rule_id"] == SYNTH_AGG_RULE for n in nodes)
        synth["n_synth_drop"] = sum(n["rule_id"] == SYNTH_DROP_RULE for n in nodes)
        stats["synth_parents"] = synth
    return ResolveResult(nodes=nodes, panel=stats, log=log)


def _working_nodes(graph_result, frame_ids):
    """Step-4 shallow copies of the graph nodes, duplicates typed; ``(nodes, reps)``."""
    nodes = [dict(n) for n in graph_result.nodes]
    for n in nodes:
        n["frame_particle"] = n["node_id"] in frame_ids
        if not n["is_representative"]:
            n["role"] = "duplicate"
            n["rule_id"] = "G-DUP"
    return nodes, [n for n in nodes if n["is_representative"]]


_TABLE_COLUMNS = (
    "node_id", "role", "rule_id", "rule_trace", "subtype", "parent", "graph_parent",
    "aggregate_id", "split_from", "n_spots", "truncated", "touches_exclusion",
    "bg_candidate", "frame_particle", "touches_border", "area", "eqdiam", "circularity", "solidity",
    "quality", "edge_contrast", "rho_in", "rho_rim", "pl", "ring_free_frac",
    "ring_rho", "ring_std", "contact", "r", "delta", "rho_shell", "coverage",
)


def roles_table(result):
    """One row per node with its role, rule and the 8.2/8.4 values (for review)."""
    rows = []
    for n in result.nodes:
        row = {col: n.get(col) for col in _TABLE_COLUMNS}
        if n["role"] == "duplicate":
            row["parent"] = n.get("representative_id")
        row["rule_trace"] = ">".join(n.get("rule_trace") or [n["rule_id"]])
        rows.append(row)
    return pd.DataFrame(rows, columns=_TABLE_COLUMNS)
