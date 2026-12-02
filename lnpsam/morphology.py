"""Image-level morphology verdict (v9).

One verdict per image, alongside the per-particle classes: the main morphology
(``hollow``, ``solid``, ``rod``, ``irregular`` or ``cluster``), how confident the
call is (``somewhat``, ``confident``, ``extremely``), a one-line reason, and any
other class that also clears its cutoff ("also present").

Per-particle class (``particles.csv`` ``shape``, :func:`particle_shape`):
``rod`` when ``morph`` is rod (the v7 aspect rule, unchanged), else ``hollow``
when a cavity was found, else ``irregular`` when the outline's circularity is
below ``measure.irregular.circularity_max`` (and the particle is not cut by the
image edge), else ``solid``. ``morph`` itself is not changed, so the v8
per-particle results stay as they are.

Counting (:func:`image_verdict`): particles cut by the image edge and possible
core-only detections are left out (their shape is unknown). Rod, irregular,
hollow and solid are shares of the remaining particles (cluster members
included). Clusters are measured by their share of the particle area, because
one cluster stands for many particles.

Each class has three cutoffs, ``[min count, min share]``; a class reaches the
highest tier whose two conditions both hold. Hollow works in one direction
only: cavity typing misses many hollow particles but rarely marks a solid one,
so a few hollow calls are evidence that most round particles are hollow. When
hollow reaches any tier, solid is not a candidate. Solid is the default when
nothing else fires. With fewer than ``min_particles`` objects in the image,
no class goes above ``somewhat``.

The main class is the candidate with the highest tier; ties go to the larger
share (for hollow, the share of round particles, hollow + solid, since the
claim is that those are hollow). The other candidates are listed as also
present. Cutoffs live in ``config.yaml`` under ``morphology``.

Pure Python: importing this module loads no pipeline code, so the GUI can use it.
"""

from __future__ import annotations

SHAPES = ("solid", "hollow", "rod", "irregular")
CLASSES = ("hollow", "rod", "irregular", "cluster", "solid")
TIERS = ("none", "somewhat", "confident", "extremely")
_RANK = {tier: i for i, tier in enumerate(TIERS)}

TIER_TEXT = {
    "none": "Not enough evidence",
    "somewhat": "Somewhat confident",
    "confident": "Confident",
    "extremely": "Extremely confident",
}
CLASS_TEXT = {
    "hollow": "Mostly hollow",
    "solid": "Mostly solid",
    "rod": "Mostly rods/needles",
    "irregular": "Mostly irregular",
    "cluster": "Mostly clusters/aggregates",
    "none": "Mixed or unclear",
    "empty": "No particles detected",
}
SHORT_TEXT = {"hollow": "hollow", "solid": "solid", "rod": "rods/needles",
              "irregular": "irregular", "cluster": "clusters/aggregates"}

# Defaults, used when the config has no ``morphology`` block. Each tier is
# [min count, min share]; for cluster the count is clusters and the share is area.
DEFAULTS = {
    "min_particles": 5,
    "hollow": {"somewhat": [2, 0.08], "confident": [3, 0.15], "extremely": [5, 0.30]},
    "rod": {"somewhat": [2, 0.20], "confident": [3, 0.30], "extremely": [5, 0.45]},
    "irregular": {"somewhat": [2, 0.40], "confident": [3, 0.50], "extremely": [5, 0.65]},
    "cluster": {"somewhat": [1, 0.25], "confident": [1, 0.40], "extremely": [1, 0.60]},
    "solid": {"somewhat": [3, 0.50], "confident": [10, 0.70], "extremely": [20, 0.85]},
}
IRREGULAR_DEFAULTS = {"circularity_max": 0.84, "skip_truncated": True}


def _missing(value):
    if value is None:
        return True
    try:
        return bool(value != value)
    except TypeError:
        return type(value).__name__ in {"NAType", "NaTType"}


def _truthy(value):
    if _missing(value):
        return False
    if isinstance(value, str):
        return value.strip().lower() in {"true", "1", "yes"}
    return bool(value)


def is_irregular(circularity, morph, truncated, irregular_cfg=None):
    """Outline flag: a non-rod particle whose circularity is below the cutoff."""
    cfg = dict(IRREGULAR_DEFAULTS, **(irregular_cfg or {}))
    if morph == "rod" or _missing(circularity):
        return False
    if cfg.get("skip_truncated", True) and truncated:
        return False
    return float(circularity) < float(cfg["circularity_max"])


def particle_shape(morph, hollow, irregular):
    """Class used for the image verdict: rod > hollow > irregular > solid."""
    if morph == "rod":
        return "rod"
    if hollow:
        return "hollow"
    if irregular:
        return "irregular"
    return "solid"


def settings(cfg=None):
    """The ``morphology`` block merged over :data:`DEFAULTS`."""
    block = (cfg or {}).get("morphology") or {}
    out = {"min_particles": int(block.get("min_particles", DEFAULTS["min_particles"]))}
    for name in CLASSES:
        tiers = dict(DEFAULTS[name], **(block.get(name) or {}))
        out[name] = {t: (int(tiers[t][0]), float(tiers[t][1])) for t in TIERS[1:]}
    return out


def tier_for(count, share, cutoffs):
    """Highest tier whose [min count, min share] both hold, else ``none``."""
    best = "none"
    for tier in TIERS[1:]:
        min_n, min_share = cutoffs[tier]
        if count >= min_n and share >= min_share - 1e-12:
            best = tier
    return best


def _cap(tier, limit):
    return tier if _RANK[tier] <= _RANK[limit] else limit


def _pct(x):
    return f"{100 * x:.0f}%"


def _rows(particles):
    """Particle rows as dicts, from a DataFrame or a list of dicts."""
    if particles is None:
        return []
    if hasattr(particles, "to_dict"):
        return particles.to_dict(orient="records")
    return list(particles)


def image_verdict(particles, aggregates=(), cfg=None, aspect_min=None):
    """The image-level verdict for one image.

    ``particles``: the ``particles.csv`` rows (DataFrame or dicts) with ``shape``
    (or ``morph``/``hollow`` for older runs), ``truncated``, ``flags``,
    ``aggregate_id`` and ``area_px``. ``aggregates``: the ``panel.json``
    aggregate rows (``area_px``). Returns a JSON-ready dict.
    """
    s = settings(cfg)
    rows = _rows(particles)
    aggregates = list(aggregates or [])

    typed = [r for r in rows
             if not _truthy(r.get("truncated")) and "POSSIBLE_CORE_ONLY" not in str(r.get("flags") or "")]
    counts = {name: 0 for name in SHAPES}
    for r in typed:
        shape = r.get("shape")
        if _missing(shape) or shape not in SHAPES:
            shape = particle_shape(r.get("morph"), _truthy(r.get("hollow")), False)
        counts[shape] += 1
    n = len(typed)
    shares = {name: (counts[name] / n if n else 0.0) for name in SHAPES}

    agg_area = float(sum(float(a.get("area_px") or 0) for a in aggregates))
    free_area = float(sum(float(r.get("area_px") or 0) for r in rows if _missing(r.get("aggregate_id"))))
    total_area = agg_area + free_area
    cluster_share = agg_area / total_area if total_area > 0 else 0.0
    n_clusters = len(aggregates)

    tiers = {
        "hollow": tier_for(counts["hollow"], shares["hollow"], s["hollow"]),
        "rod": tier_for(counts["rod"], shares["rod"], s["rod"]),
        "irregular": tier_for(counts["irregular"], shares["irregular"], s["irregular"]),
        "cluster": tier_for(n_clusters, cluster_share, s["cluster"]),
    }
    # Solid never overrides hollow evidence.
    tiers["solid"] = "none" if tiers["hollow"] != "none" else tier_for(counts["solid"], shares["solid"], s["solid"])
    n_objects = n + n_clusters
    capped = n_objects < s["min_particles"]
    if capped:
        tiers = {k: _cap(v, "somewhat") for k, v in tiers.items()}

    weight = {
        "hollow": shares["hollow"] + shares["solid"],
        "rod": shares["rod"],
        "irregular": shares["irregular"],
        "cluster": cluster_share,
        "solid": shares["solid"],
    }
    candidates = sorted((c for c in CLASSES if tiers[c] != "none"),
                        key=lambda c: (_RANK[tiers[c]], weight[c]), reverse=True)

    if n == 0 and n_clusters == 0:
        main, tier = "empty", "none"
        reason = "No particles were detected in this image."
    elif not candidates:
        main, tier = "none", "none"
        reason = (f"No class reaches its cutoff ({_breakdown(counts, n)}"
                  + (f"; clusters cover {_pct(cluster_share)} of the particle area" if n_clusters else "") + ").")
    else:
        main, tier = candidates[0], tiers[candidates[0]]
        reason = _reason(main, counts, n, cluster_share, n_clusters, aspect_min)
        if capped:
            reason += f" Only {n_objects} object{'s' if n_objects != 1 else ''} counted, so confidence is capped."

    secondary = [{"class": c, "tier": tiers[c], "label": SHORT_TEXT[c], "confidence": TIER_TEXT[tiers[c]]}
                 for c in candidates[1:]]
    return {
        "main": main,
        "tier": tier,
        "label": CLASS_TEXT[main],
        "confidence": TIER_TEXT[tier],
        "reason": reason,
        "secondary": secondary,
        "n_typed": n,
        "n_clusters": n_clusters,
        "counts": counts,
        "shares": {k: round(v, 4) for k, v in shares.items()},
        "cluster_area_share": round(cluster_share, 4),
        "tiers": tiers,
    }


def _breakdown(counts, n):
    if not n:
        return "no whole particles"
    noun = {"solid": "solid", "hollow": "hollow", "rod": "rod/needle", "irregular": "irregular"}
    parts = [f"{counts[k]} {noun[k]}" for k in ("solid", "hollow", "rod", "irregular") if counts[k]]
    return f"{n} particles: " + ", ".join(parts)


def _reason(main, counts, n, cluster_share, n_clusters, aspect_min):
    if main == "hollow":
        text = f"{counts['hollow']} of {n} particles ({_pct(counts['hollow'] / n)}) show a cavity."
        if counts["solid"]:
            text += (" Cavity detection misses many hollow particles but rarely marks a solid one, "
                     "so the particles typed solid are likely hollow too.")
        return text
    if main == "solid":
        cav = counts["hollow"]
        tail = "none show a cavity" if cav == 0 else f"{cav} show{'s' if cav == 1 else ''} a cavity, too few to suggest hollow"
        return f"{counts['solid']} of {n} particles ({_pct(counts['solid'] / n)}) are solid; {tail}."
    if main == "rod":
        rule = f" (aspect ratio at least {aspect_min:g})" if aspect_min else ""
        return f"{counts['rod']} of {n} particles ({_pct(counts['rod'] / n)}) are elongated{rule}."
    if main == "irregular":
        return f"{counts['irregular']} of {n} particles ({_pct(counts['irregular'] / n)}) have irregular, non-round outlines."
    if main == "cluster":
        return (f"Clusters cover {_pct(cluster_share)} of the particle area "
                f"({n_clusters} cluster{'s' if n_clusters != 1 else ''}).")
    raise ValueError(main)


def verdict_text(verdict):
    """One line for logs and the GUI, e.g. ``Mostly hollow (Extremely confident)``."""
    if not verdict:
        return ""
    if verdict["main"] in ("none", "empty"):
        return verdict["label"]
    return f"{verdict['label']} ({verdict['confidence']})"


def secondary_text(verdict):
    """``clusters/aggregates (Somewhat confident)``; empty when nothing else clears a cutoff."""
    return "; ".join(f"{s['label']} ({s['confidence']})" for s in (verdict or {}).get("secondary", []))


def panel_columns(verdict):
    """Flat ``panels_all.csv`` columns for one verdict."""
    v = verdict or {}
    row = {
        "morph_main": v.get("main"),
        "morph_tier": v.get("tier"),
        "morph_secondary": ";".join(f"{s['class']}:{s['tier']}" for s in v.get("secondary", [])),
        "morph_n_typed": v.get("n_typed"),
        "morph_cluster_area_share": v.get("cluster_area_share"),
    }
    for name in SHAPES:
        row[f"morph_share_{name}"] = (v.get("shares") or {}).get(name)
    return row

