"""Verifier training: held-out groups stay held out, and the rules comparison adds up."""

import numpy as np
import pandas as pd
import pytest

import lnpsam.verifier_train as vt
from lnpsam.verifier_features import FEATURES


def _table(n_groups=4, per_group=20, seed=0):
    rng = np.random.default_rng(seed)
    rows = []
    for g in range(n_groups):
        for i in range(per_group):
            label = float(i % 2)
            row = {"candidate_id": f"p{g}:k:{i}", "source": "lab" if g < 2 else "literature",
                   "panel_id": f"p{g}", "image_group": f"g{g}", "split": "train", "label": label,
                   "tags": "needle" if label and i % 4 == 1 else "", "rules_role": "particle",
                   "rules_reported_particle": int(rng.random() < (0.7 if label else 0.3)), "log_aspect": 0.1}
            row.update({c: rng.normal(label, 1.0) for c in FEATURES})
            row["touches_exclusion"] = 0.0
            row.update({f"{p}{j:03d}": rng.normal(label, 1.0) for p in ("in_", "out_", "cls_") for j in range(4)})
            rows.append(row)
    table = pd.DataFrame(rows)
    table.loc[0, "split"] = "validation"
    table.loc[1, "label"] = np.nan
    tags = table["tags"].fillna("")
    return table.assign(needle=tags.str.contains("needle"), hollow=tags.str.contains("hollow"),
                        long_thin=False)


def test_only_labeled_training_rows_are_used_and_constant_features_dropped():
    train = vt.training_rows(_table())
    assert len(train) == 78 and set(train["split"]) == {"train"}
    measured, dino = vt.feature_columns(train)
    assert "touches_exclusion" not in measured and len(dino) == 12


def test_each_group_is_scored_by_models_that_never_saw_it(monkeypatch):
    train = vt.training_rows(_table())
    seen = []
    real_fit = vt.fit

    def spy(rows, measured, dino):
        seen.append(set(rows["image_group"]))
        return real_fit(rows, measured, dino)

    monkeypatch.setattr(vt, "fit", spy)
    scored = vt.grouped_cv(train, *vt.feature_columns(train))
    assert seen == [{"g1", "g2", "g3"}, {"g0", "g2", "g3"}, {"g0", "g1", "g3"}, {"g0", "g1", "g2"}]
    assert scored[["p_A", "p_B", "p_C"]].notna().all().all()
    assert np.allclose(scored["p_C"], (scored["p_A"] + scored["p_B"]) / 2)


def test_rules_comparison_for_a_perfect_classifier():
    scored = vt.training_rows(_table())[["candidate_id", "source", "image_group", "label", "needle", "hollow",
                                         "long_thin", "rules_reported_particle"]].copy()
    for v in vt.VERSIONS:
        scored[f"p_{v}"] = scored["label"] * 0.9 + 0.05
    summary = vt.compare_with_rules(scored).set_index(["source", "version"])
    for source in ("lab", "literature"):
        c = summary.loc[(source, "C")]
        assert c["auc"] == 1 and c["particles_kept"] == 1 and c["bg_kept"] == 0
        assert c["particles_kept_at_rules_bg_rate"] == 1 and c["bg_kept_at_rules_particle_rate"] == 0
        rules = summary.loc[(source, "current rules")]
        d = scored[scored["source"].eq(source)]
        assert rules["particles_kept"] == pytest.approx(d.loc[d.label.eq(1), "rules_reported_particle"].mean())
