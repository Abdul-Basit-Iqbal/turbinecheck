"""Regenerate every TurbineCheck v0.1.0 result from data.txt.

    python scripts/run_all.py --data data/data.txt

Writes to outputs/: metrics.md, metrics.csv, test_pairs.csv, failure_analysis.md,
pred_vs_true.png, run_info.json. All data is simulated (UCI CODLAG benchmark).
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import random
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sklearn
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score, roc_auc_score

import turbinecheck
from turbinecheck.data import TARGETS, load_dataset, validate
from turbinecheck.features import add_indicators, feature_columns, select_channels
from turbinecheck.models import ZScoreBaseline, fit_ridge, pair_groups
from turbinecheck.split import check_no_overlap, lattice_split, random_split

SEED = 0
N_BOOT = 1000
RANDOM_SEEDS = range(10)
# "Degraded" for the detection comparison: either coefficient past the midpoint of its range.
KMC_MID, KMT_MID = 0.975, 0.9875


def set_seeds(seed: int = SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)


def degraded(df: pd.DataFrame) -> np.ndarray:
    return ((df["kMc"] < KMC_MID) | (df["kMt"] < KMT_MID)).to_numpy()


def decay_score(pred: np.ndarray) -> np.ndarray:
    """Ridge-based degradation score: larger predicted decay, as a fraction of each range."""
    return np.maximum((1 - pred[:, 0]) / 0.05, (1 - pred[:, 1]) / 0.025)


def fit_and_predict(df: pd.DataFrame, split, channels_all=None):
    train, test = df.iloc[split.train_idx], df.iloc[split.test_idx]
    channels, dropped = select_channels(train)
    feats = feature_columns(channels)
    search = fit_ridge(train[feats].to_numpy(), train[TARGETS].to_numpy(), pair_groups(train))
    pred = search.predict(test[feats].to_numpy())
    mean_pred = np.tile(train[TARGETS].mean().to_numpy(), (len(test), 1))
    z = ZScoreBaseline(channels).fit(train)
    return {
        "train": train, "test": test, "channels": channels, "dropped": dropped,
        "features": feats, "alpha": float(search.best_params_["ridge__alpha"]),
        "pred": pred, "mean_pred": mean_pred,
        "z_score": z.score(test), "z_flag": z.flag(test), "z_ref_rows": z.n_ref_,
    }


def metrics(test: pd.DataFrame, r: dict, rows: np.ndarray | None = None) -> dict:
    idx = slice(None) if rows is None else rows
    y = test[TARGETS].to_numpy()[idx]
    out = {}
    for name, p in (("Mean of training targets", r["mean_pred"][idx]), ("Ridge", r["pred"][idx])):
        for j, t in enumerate(TARGETS):
            out[(name, t, "MAE")] = mean_absolute_error(y[:, j], p[:, j])
            out[(name, t, "RMSE")] = mean_squared_error(y[:, j], p[:, j]) ** 0.5
            out[(name, t, "R2")] = r2_score(y[:, j], p[:, j])
    lab = degraded(test.iloc[idx] if rows is not None else test)
    out[("Z-score baseline", "degraded", "AUROC")] = roc_auc_score(lab, r["z_score"][idx])
    flags = r["z_flag"][idx]
    out[("Z-score baseline", "degraded", "flag rate, degraded rows")] = float(flags[lab].mean())
    out[("Z-score baseline", "degraded", "flag rate, other rows")] = float(flags[~lab].mean())
    out[("Ridge", "degraded", "AUROC")] = roc_auc_score(lab, decay_score(r["pred"][idx]))
    return out


def group_bootstrap(test: pd.DataFrame, r: dict, n: int, seed: int) -> pd.DataFrame:
    g = pair_groups(test)
    members = [np.flatnonzero(g == k) for k in range(g.max() + 1)]
    rng = np.random.default_rng(seed)
    draws = []
    for _ in range(n):
        pick = rng.integers(0, len(members), len(members))
        draws.append(metrics(test, r, np.concatenate([members[k] for k in pick])))
    return pd.DataFrame(draws)


def fmt(x: float, key) -> str:
    return f"{x:.1%}" if key[2].startswith("flag rate") else (f"{x:.3f}" if key[2] in ("R2", "AUROC") else f"{x:.5f}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=os.environ.get("TURBINECHECK_DATA", "data/data.txt"))
    ap.add_argument("--out", default="outputs")
    args = ap.parse_args()
    set_seeds()
    out = Path(args.out)
    out.mkdir(exist_ok=True)

    df = load_dataset(args.data)
    summary = validate(df)
    df = add_indicators(df, select_channels(df)[0])  # per-pair only; no cross-pair information

    split = lattice_split(df)
    split_info = check_no_overlap(df, split)
    split.to_frame().to_csv(out / "test_pairs.csv", index=False)
    r = fit_and_predict(df, split)
    test = r["test"]

    point = metrics(test, r)
    boot = group_bootstrap(test, r, N_BOOT, SEED)
    rand = pd.DataFrame([metrics(rr["test"], rr) for rr in
                         (fit_and_predict(df, random_split(df, 0.2, s)) for s in RANDOM_SEEDS)])

    rows = []
    for key, val in point.items():
        lo, hi = boot[key].quantile([0.025, 0.975])
        rows.append({"method": key[0], "target": key[1], "metric": key[2], "lattice": val,
                     "ci_low": lo, "ci_high": hi,
                     "random_mean": rand[key].mean(), "random_sd": rand[key].std(ddof=1)})
    table = pd.DataFrame(rows)
    table.to_csv(out / "metrics.csv", index=False)

    md = ["# TurbineCheck metrics (simulated data)", "",
          "Simulated UCI CODLAG benchmark only. Not vessel results.", "",
          f"Test set: fixed lattice of {split_info['test_pairs']} held-out decay pairs "
          f"({split_info['test_rows']} rows); train: {split_info['train_pairs']} pairs. "
          f"95% CI: group bootstrap over test pairs ({N_BOOT} resamples). "
          f"Random splits: {len(RANDOM_SEEDS)} seeded random 20% pair splits, mean ± sd.", "",
          "| Method | Target | Metric | Lattice test | 95% CI | Random splits |",
          "|---|---|---|---|---|---|"]
    for row in table.itertuples():
        k = (row.method, row.target, row.metric)
        md.append(f"| {row.method} | {row.target} | {row.metric} | {fmt(row.lattice, k)} | "
                  f"{fmt(row.ci_low, k)} to {fmt(row.ci_high, k)} | "
                  f"{fmt(row.random_mean, k)} ± {fmt(row.random_sd, k)} |")
    md += ["", f"Ridge alpha (grouped 5-fold CV on training pairs): {r['alpha']:.3g}. "
           f"Features: {len(r['features'])} ({', '.join(r['channels'])} plus lp, v and 3 indicators each).",
           f"Dropped channels: " + "; ".join(f"{k}: {v}" for k, v in r["dropped"].items()) + ".",
           f"'degraded' = kMc < {KMC_MID} or kMt < {KMT_MID} (past the midpoint of either range); "
           "AUROC compares how well each method's score ranks degraded above less-degraded rows.",
           f"Z-score baseline: per-speed mean and std from {r['z_ref_rows']} healthy training rows "
           "(kMc >= 0.995 and kMt >= 0.9975); flag when any channel |z| > 3."]
    (out / "metrics.md").write_text("\n".join(md) + "\n")

    # Failure analysis
    err = test[TARGETS + ["v"]].copy()
    err["err_kMc"] = r["pred"][:, 0] - test["kMc"].to_numpy()
    err["err_kMt"] = r["pred"][:, 1] - test["kMt"].to_numpy()
    per_pair = err.groupby(TARGETS).agg(mae_kMc=("err_kMc", lambda e: e.abs().mean()),
                                        mae_kMt=("err_kMt", lambda e: e.abs().mean())).reset_index()
    by_speed = err.groupby("v").agg(mae_kMc=("err_kMc", lambda e: e.abs().mean()),
                                    mae_kMt=("err_kMt", lambda e: e.abs().mean()))
    err["kMc_band"] = pd.cut(err["kMc"], [0.9495, 0.9625, 0.975, 0.9875, 1.0005],
                             labels=["0.950-0.962", "0.963-0.975", "0.976-0.987", "0.988-1.000"])
    err["kMt_band"] = pd.cut(err["kMt"], [0.9745, 0.98, 0.9875, 0.9935, 1.0005],
                             labels=["0.975-0.980", "0.981-0.987", "0.988-0.993", "0.994-1.000"])
    band_c = err.groupby("kMc_band", observed=True)["err_kMc"].agg(lambda e: e.abs().mean())
    band_t = err.groupby("kMt_band", observed=True)["err_kMt"].agg(lambda e: e.abs().mean())
    fa = ["# Failure analysis (ridge, lattice test set, simulated data)", "",
          f"Overall MAE: kMc {np.abs(err.err_kMc).mean():.5f}, kMt {np.abs(err.err_kMt).mean():.5f}. "
          f"Worst single row: kMc {np.abs(err.err_kMc).max():.5f}, kMt {np.abs(err.err_kMt).max():.5f}.", "",
          "## MAE by ship speed", "", by_speed.to_markdown(floatfmt=".5f"), "",
          "## kMc MAE by true kMc band", "", band_c.to_frame("MAE kMc").to_markdown(floatfmt=".5f"), "",
          "## kMt MAE by true kMt band", "", band_t.to_frame("MAE kMt").to_markdown(floatfmt=".5f"), "",
          "## 10 worst test pairs for kMc", "",
          per_pair.nlargest(10, "mae_kMc").to_markdown(index=False, floatfmt=".5f"), "",
          "## 10 worst test pairs for kMt", "",
          per_pair.nlargest(10, "mae_kMt").to_markdown(index=False, floatfmt=".5f"), ""]
    (out / "failure_analysis.md").write_text("\n".join(fa))

    # Figure
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.6))
    for j, (t, ax) in enumerate(zip(TARGETS, axes)):
        y, p = test[t].to_numpy(), r["pred"][:, j]
        ax.scatter(y, p, s=6, alpha=0.25, color="#4C72B0", label="test rows")
        pm = pd.Series(p).groupby(y).mean()
        ax.scatter(pm.index, pm.values, s=18, color="#C44E52", label="mean per true value")
        lims = [min(y.min(), p.min()), max(y.max(), p.max())]
        ax.plot(lims, lims, "k--", lw=1, label="perfect")
        ax.set_xlabel(f"true {t}")
        ax.set_ylabel(f"predicted {t}")
        ax.set_title(f"{t}: MAE {point[('Ridge', t, 'MAE')]:.5f}, R² {point[('Ridge', t, 'R2')]:.3f}")
        ax.legend(fontsize=8)
    fig.suptitle("TurbineCheck ridge model on held-out decay pairs (simulated UCI CODLAG data)")
    fig.tight_layout()
    fig.savefig(out / "pred_vs_true.png", dpi=150)

    info = {"turbinecheck": turbinecheck.__version__, "python": platform.python_version(),
            "numpy": np.__version__, "pandas": pd.__version__, "sklearn": sklearn.__version__,
            "seed": SEED, "dataset": summary, "split": split_info, "ridge_alpha": r["alpha"],
            "dropped_channels": r["dropped"]}
    (out / "run_info.json").write_text(json.dumps(info, indent=2))
    print((out / "metrics.md").read_text())


if __name__ == "__main__":
    main()
