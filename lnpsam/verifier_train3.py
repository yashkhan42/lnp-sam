"""Particle / cluster / background verifier (classifier v3): train, cross-validate, check on validation.

    python -m lnpsam.verifier_train3

Same two halves as ``verifier_train`` (A: measured features -> boosted trees; B: DINOv2 vectors
-> logistic regression; C: their average), now with three classes. The classes are weighted
equally while training ("balanced"), so the smaller cluster class is not drowned out.

Decision for one outline:
1. cluster, when C gives cluster the highest probability;
2. otherwise particle, when p_particle / (p_particle + p_background) >= the frozen v2 cutoff
   (0.45) and the current rules did not call it gap or rejected (the v2 veto);
3. otherwise background.

Grouped cross-validation on the training split (an image group, or a whole literature paper,
held out at a time), then the final models are scored on validation. Test is never read here:
it is kept for one end-to-end run of the finished pipeline.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .verifier_train import GBT_PARAMS, LOGREG_C, feature_columns, load_table

CLASSES = ("particle", "cluster", "background")
DECISION_TO_CLASS = {"particle_good": 0, "particle_poor": 0, "cluster": 1, "background": 2}
CUTOFF = 0.45
VETO = ("gap", "rejected")


def labeled_rows(table, split):
    rows = table[table["split"].eq(split) & table["decision"].isin(DECISION_TO_CLASS)].reset_index(drop=True)
    return rows.assign(y=rows["decision"].map(DECISION_TO_CLASS).astype(int))


def fit3(train, measured, dino):
    y = train["y"].to_numpy(int)
    a = HistGradientBoostingClassifier(**GBT_PARAMS, class_weight="balanced").fit(train[measured].to_numpy(float), y)
    b = make_pipeline(StandardScaler(), LogisticRegression(C=LOGREG_C, max_iter=5000, class_weight="balanced")).fit(
        train[dino].to_numpy(float), y)
    return {"A": a, "B": b, "measured": measured, "dino": dino, "classes": CLASSES}


def predict3(models, rows):
    """(N, 3) probabilities in CLASSES order for version C (mean of A and B)."""
    p_a = models["A"].predict_proba(rows[models["measured"]].to_numpy(float))
    p_b = models["B"].predict_proba(rows[models["dino"]].to_numpy(float))
    return (p_a + p_b) / 2


def decide(proba, rules_role, cutoff=CUTOFF, veto=VETO):
    """Class index per outline (0 particle, 1 cluster, 2 background)."""
    proba = np.asarray(proba)
    cluster = proba.argmax(1) == 1
    particle_share = proba[:, 0] / np.maximum(proba[:, 0] + proba[:, 2], 1e-9)
    vetoed = np.isin(np.asarray(rules_role), list(veto))
    return np.where(cluster, 1, np.where((particle_share >= cutoff) & ~vetoed, 0, 2))


def grouped_cv3(train, measured, dino, group="image_group"):
    proba = np.full((len(train), 3), np.nan)
    for held_out in sorted(train[group].unique()):
        test = train[group].eq(held_out).to_numpy()
        proba[test] = predict3(fit3(train[~test], measured, dino), train[test])
    return proba


def scored_frame(rows, proba):
    out = rows[["candidate_id", "source", "panel_id", "image_group", "decision", "y", "tags", "needle", "hollow",
                "rules_role", "rules_reported_particle"]].copy()
    for i, name in enumerate(CLASSES):
        out[f"p_{name}"] = proba[:, i]
    out["call"] = [CLASSES[i] for i in decide(proba, rows["rules_role"])]
    return out


def summary(scored):
    """What happens to each true class: share called particle / cluster / background, rules beside it."""
    rows = []
    for source, d in [("all", scored)] + list(scored.groupby("source", sort=True)):
        for true in CLASSES:
            t = d[d["y"].eq(CLASSES.index(true))]
            if t.empty:
                continue
            row = {"source": source, "true_class": true, "outlines": len(t),
                   "rules_reported_as_particle": float(t["rules_reported_particle"].astype(bool).mean())}
            for call in CLASSES:
                row[f"called_{call}"] = float(t["call"].eq(call).mean())
            rows.append(row)
    return pd.DataFrame(rows)


def main():
    import joblib
    import sklearn

    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    repo = Path(__file__).resolve().parents[1]
    parser.add_argument("--features", type=Path, default=repo / "runs/verifier_features_v1")
    parser.add_argument("--out", type=Path, default=repo / "runs/verifier_classifier_v3")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    table = load_table(args.features)
    train = labeled_rows(table, "train")
    measured, dino = feature_columns(train)
    cv = scored_frame(train, grouped_cv3(train, measured, dino))
    models = fit3(train, measured, dino)
    validation = labeled_rows(table, "validation")
    val = scored_frame(validation, predict3(models, validation))

    cv.to_csv(args.out / "cv_train_predictions.csv", index=False)
    val.to_csv(args.out / "validation_predictions.csv", index=False)
    cv_summary, val_summary = summary(cv), summary(val)
    cv_summary.to_csv(args.out / "cv_train_summary.csv", index=False)
    val_summary.to_csv(args.out / "validation_summary.csv", index=False)
    joblib.dump(models, args.out / "models.joblib")
    (args.out / "models.json").write_text(json.dumps({
        "classes": CLASSES, "class_weight": "balanced", "gbt_params": GBT_PARAMS, "logreg_C": LOGREG_C,
        "decision": {"cluster": "argmax of C", "particle": f"p_particle/(p_particle+p_background) >= {CUTOFF}, "
                     f"rules role not in {list(VETO)}", "background": "otherwise"},
        "measured_features": measured, "dino_columns": len(dino),
        "training_outlines": len(train), "training_counts": train["decision"].map(
            lambda d: CLASSES[DECISION_TO_CLASS[d]]).value_counts().to_dict(),
        "sklearn": sklearn.__version__}, indent=1))

    pd.set_option("display.width", 220)
    print(f"{len(train)} training outlines: {dict(train['y'].map(dict(enumerate(CLASSES))).value_counts())}")
    for name, s in (("TRAIN (held-out groups)", cv_summary), ("VALIDATION", val_summary)):
        print(name)
        print(s[s["source"].eq("all") | s["source"].eq("literature")].round(2).to_string(index=False))
    print(f"Written: {args.out}")


if __name__ == "__main__":
    main()
