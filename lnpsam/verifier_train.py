"""Train the particle/background verifier and score it on held-out training images (step 3).

    python -m lnpsam.verifier_train

Uses only the ``train`` split. Validation and test outlines are never read into a model here.

Three versions, all predicting "particle (good or poor)" vs "background":

- A: the measured features (step 1) -> gradient-boosted trees
- B: the DINOv2 vectors (step 2) -> logistic regression
- C: the average of A's and B's probabilities

Scoring is grouped cross-validation: each image group is held out in turn (a lab image or
field group; for literature, a whole paper), the models are trained on everything else, and
the held-out outlines are scored. Every training outline therefore gets a score from models
that never saw its image (or, for literature, its paper).

The current rules (Step 4 role + Step 6 reporting) are compared on the same outlines: at the
rules' own strictness (same share of background let through, or same share of particles
kept), and at a plain 0.5 cutoff. The final cutoff is chosen later, on validation.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .verifier_features import FEATURES

DINO_PREFIXES = ("in_", "out_", "cls_")
GBT_PARAMS = dict(learning_rate=0.05, max_iter=300, max_leaf_nodes=8, min_samples_leaf=10,
                  l2_regularization=1.0, random_state=0)
LOGREG_C = 0.01
VERSIONS = ("A", "B", "C")


def load_table(features_dir):
    """Measured features joined with the DINOv2 vectors, one row per outline."""
    features_dir = Path(features_dir)
    measured = pd.read_csv(features_dir / "measured_features.csv")
    # Vectors of the hard-example pool are reused for its labeled outlines: same model, same crop.
    parts = [features_dir / "dinov2_vits14.parquet", features_dir / "dinov2_vits14_pool.parquet"]
    dino = pd.concat([pd.read_parquet(p) for p in parts if p.exists()], ignore_index=True)
    dino = dino.drop_duplicates("candidate_id", keep="first")
    dino = dino.drop(columns=[c for c in ("folder", "panel_id", "node_id", "crop_side_px") if c in dino])
    table = measured.merge(dino, on="candidate_id", how="inner", validate="1:1")
    if len(table) != len(measured):
        raise ValueError(f"{len(measured) - len(table)} outlines have no DINOv2 vector; rerun verifier_embed")
    tags = table["tags"].fillna("")
    return table.assign(needle=tags.str.contains("needle"), hollow=tags.str.contains("hollow"),
                        long_thin=np.exp(table["log_aspect"]) >= np.e)


def training_rows(table):
    rows = table[table["split"].eq("train") & table["label"].notna()].reset_index(drop=True)
    assert set(rows["split"]) == {"train"}
    return rows


def feature_columns(train):
    """Measured features that vary in training (constant ones carry nothing), and the DINOv2 columns."""
    measured = [c for c in FEATURES if train[c].nunique() > 1]
    dino = [c for c in train.columns if c.startswith(DINO_PREFIXES)]
    return measured, dino


def fit(train, measured, dino):
    y = train["label"].to_numpy(int)
    a = HistGradientBoostingClassifier(**GBT_PARAMS).fit(train[measured].to_numpy(float), y)
    b = make_pipeline(StandardScaler(), LogisticRegression(C=LOGREG_C, max_iter=5000)).fit(
        train[dino].to_numpy(float), y)
    return {"A": a, "B": b, "measured": measured, "dino": dino}


def predict(models, rows):
    p_a = models["A"].predict_proba(rows[models["measured"]].to_numpy(float))[:, 1]
    p_b = models["B"].predict_proba(rows[models["dino"]].to_numpy(float))[:, 1]
    return {"A": p_a, "B": p_b, "C": (p_a + p_b) / 2}


def grouped_cv(train, measured, dino, group="image_group"):
    """Held-out-group probabilities for every training outline."""
    out = train[["candidate_id", "source", "panel_id", group, "label", "tags", "needle", "hollow", "long_thin",
                 "rules_role", "rules_reported_particle"]].copy()
    for v in VERSIONS:
        out[f"p_{v}"] = np.nan
    for held_out in sorted(train[group].unique()):
        test = train[group].eq(held_out).to_numpy()
        models = fit(train[~test], measured, dino)
        for v, p in predict(models, train[test]).items():
            out.loc[test, f"p_{v}"] = p
    assert out[[f"p_{v}" for v in VERSIONS]].notna().all().all()
    return out


def _share(x):
    return float(np.mean(x)) if len(x) else np.nan


def compare_with_rules(scored, cutoff=0.5):
    """Per source: current rules vs each version, at matched strictness and at ``cutoff``."""
    rows = []
    for source, d in scored.groupby("source", sort=True):
        y = d["label"].to_numpy(int)
        rules = d["rules_reported_particle"].to_numpy(bool)
        part, bg = y == 1, y == 0
        rules_part, rules_bg = rules[part].mean(), rules[bg].mean()
        base = {"source": source, "particles": int(part.sum()), "background": int(bg.sum())}
        rows.append(dict(base, version="current rules", auc=np.nan,
                         particles_kept_at_rules_bg_rate=rules_part, bg_kept_at_rules_particle_rate=rules_bg,
                         particles_kept=rules_part, bg_kept=rules_bg,
                         needles_kept=_share(rules[part & d["needle"].to_numpy()]),
                         hollow_kept=_share(rules[part & d["hollow"].to_numpy()]),
                         long_thin_particles_kept=_share(rules[part & d["long_thin"].to_numpy()]),
                         long_thin_bg_kept=_share(rules[bg & d["long_thin"].to_numpy()])))
        for v in VERSIONS:
            p = d[f"p_{v}"].to_numpy()
            keep = p >= cutoff
            at_bg = p[part] > np.quantile(p[bg], 1 - rules_bg)       # lets through as much background as the rules
            at_part = p[bg] > np.quantile(p[part], 1 - rules_part)   # keeps as many particles as the rules
            rows.append(dict(base, version=v, auc=roc_auc_score(y, p),
                             particles_kept_at_rules_bg_rate=at_bg.mean(), bg_kept_at_rules_particle_rate=at_part.mean(),
                             particles_kept=keep[part].mean(), bg_kept=keep[bg].mean(),
                             needles_kept=_share(keep[part & d["needle"].to_numpy()]),
                             hollow_kept=_share(keep[part & d["hollow"].to_numpy()]),
                             long_thin_particles_kept=_share(keep[part & d["long_thin"].to_numpy()]),
                             long_thin_bg_kept=_share(keep[bg & d["long_thin"].to_numpy()])))
    return pd.DataFrame(rows)


def per_group(scored, group="image_group", cutoff=0.5):
    rows = []
    for name, d in scored.groupby(group, sort=True):
        y = d["label"].to_numpy(int)
        rules = d["rules_reported_particle"].to_numpy(bool)
        row = {"group": name, "source": d["source"].iloc[0], "outlines": len(d), "particles": int(y.sum()),
               "rules_particles_kept": _share(rules[y == 1]), "rules_bg_kept": _share(rules[y == 0])}
        for v in VERSIONS:
            p = d[f"p_{v}"].to_numpy()
            row[f"auc_{v}"] = roc_auc_score(y, p) if 0 < y.sum() < len(y) else np.nan
        p = d["p_C"].to_numpy()
        row["C_particles_kept"], row["C_bg_kept"] = _share(p[y == 1] >= cutoff), _share(p[y == 0] >= cutoff)
        rows.append(row)
    return pd.DataFrame(rows)


def _sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    import joblib
    import sklearn

    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    repo = Path(__file__).resolve().parents[1]
    parser.add_argument("--features", type=Path, default=repo / "runs/verifier_features_v1")
    parser.add_argument("--out", type=Path, default=repo / "runs/verifier_classifier_v1")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    table = load_table(args.features)
    train = training_rows(table)
    measured, dino = feature_columns(train)
    scored = grouped_cv(train, measured, dino)
    summary = compare_with_rules(scored)
    groups = per_group(scored)
    scored.to_csv(args.out / "cv_train_predictions.csv", index=False)
    summary.to_csv(args.out / "cv_train_summary.csv", index=False)
    groups.to_csv(args.out / "cv_train_per_group.csv", index=False)

    models = fit(train, measured, dino)                    # final models: all training outlines
    joblib.dump(models, args.out / "models.joblib")
    meta = {"versions": {"A": "measured features -> HistGradientBoostingClassifier",
                         "B": "DINOv2 in/out/cls vectors -> StandardScaler + LogisticRegression",
                         "C": "mean of A and B probabilities"},
            "gbt_params": GBT_PARAMS, "logreg_C": LOGREG_C,
            "measured_features": measured, "dino_columns": len(dino),
            "dropped_constant_features": [c for c in FEATURES if c not in measured],
            "training_outlines": len(train), "training_particles": int(train["label"].sum()),
            "cv_groups": int(train["image_group"].nunique()), "cv_group_column": "image_group",
            "sklearn": sklearn.__version__,
            "inputs_sha256": {name: _sha(args.features / name)
                              for name in ("measured_features.csv", "dinov2_vits14.parquet", "dinov2_vits14_pool.parquet")
                              if (args.features / name).exists()}}
    (args.out / "models.json").write_text(json.dumps(meta, indent=1))

    pd.set_option("display.width", 220)
    cols = ["source", "version", "auc", "particles_kept_at_rules_bg_rate", "bg_kept_at_rules_particle_rate",
            "particles_kept", "bg_kept", "needles_kept", "hollow_kept"]
    print(f"{len(train)} training outlines ({int(train['label'].sum())} particles), "
          f"{train['image_group'].nunique()} held-out groups, {len(measured)} measured features, {len(dino)} DINOv2 numbers")
    print(summary[cols].round(2).to_string(index=False))
    print(f"Written: {args.out}")


if __name__ == "__main__":
    main()
