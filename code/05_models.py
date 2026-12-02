"""Step 10: tune and compare the candidate models on the final columns with the hv_blocks folds."""
import numpy as np
import pandas as pd

import config as cfg
from functions.data import save_table
from functions.features import depth_from_anomaly, load_development, load_target_cycle, season_of
from functions.models import CLIP_PREFIX, MODEL_SPECS, SeasonalClimatology, build_pipeline, pipeline_grid, tune
from functions.plots import bootstrap_ci_plot, by_fold_boxplot, oof_predictions_plot, season_metrics_plot, taylor_plot
from functions.evaluation import block_bootstrap, compare, hv_block_splits, metrics, metrics_table, summarize_folds

SITE = cfg.site_override("sdh1")   # GW_SITE overrides it (batch runs)
hv_v, hv_h = cfg.SITES[SITE]["hv_v"], cfg.SITES[SITE]["hv_h"]   # hv_blocks folds of this site
BASELINE = "climatology"

decisions = cfg.decisions(SITE)
if decisions["FINAL_COLUMNS"] is None:
    raise SystemExit(f"Set FINAL_COLUMNS for {SITE} in config.py DECISIONS first (your choice of features).")
out_dir = cfg.out_dir(SITE, "05_models")

# 1. Load the development period only, the hv_blocks folds and the clip limits (the physical range of the depth).
X, y = load_development(cfg.processed_path("development", SITE))
splits = hv_block_splits(X.index, hv_v, hv_h)
anomaly_target = cfg.target_is_anomaly()   # target = z-anomaly of the depth: no physical clip in z, metrics also in cm
unit = "z" if anomaly_target else "cm"
tag = SITE if cfg.ITERATION == "raw" and cfg.RUN is None else f"{SITE} [{cfg.ITERATION}" + (f" {cfg.RUN}]" if cfg.RUN else "]")   # prefix of figure titles
limits = (-np.inf, np.inf) if anomaly_target else cfg.SITES[SITE]["physical_range_cm"]   # no clip at all in z

# 2. Tune every candidate on the hv_blocks folds: the configuration with the lowest mean RMSE across folds.
#    hybrid_staged takes the ElasticNet chosen for elastic_net and only tunes its trees (see MODEL_SPECS).
models = {BASELINE: SeasonalClimatology()}
tuning, best_params = [], {}
for name in MODEL_SPECS:
    pipe = build_pipeline(name, cfg, decisions["FINAL_COLUMNS"], limits=limits, seed=cfg.SEED)
    fixed = {}
    if name == "hybrid_staged":
        if "elastic_net" not in best_params:
            raise SystemExit("hybrid_staged reuses the ElasticNet of elastic_net: elastic_net must be tuned before it "
                             "(put it first in MODEL_SPECS).")
        fixed = {CLIP_PREFIX + f"lin__enet__{k}": best_params["elastic_net"][CLIP_PREFIX + k] for k in ("alpha", "l1_ratio")}
        pipe.set_params(**fixed)
    best_params[name], summary = tune(pipe, pipeline_grid(name, cfg), X, y, splits)
    best_params[name] = fixed | best_params[name]
    summary["params"] = [fixed | p for p in summary["params"]]
    models[name] = pipe.set_params(**best_params[name])
    tuning.append(summary.assign(model=name))

# 3. Evaluate the tuned models and the climatology fold by fold (skill against the climatology on the same days),
#    then on the pooled out-of-fold predictions, overall and by season.
by_fold, oof = compare(models, X, y, splits, BASELINE)
summary = summarize_folds(by_fold)
preds = oof.drop(columns="observed")
oof_metrics = metrics_table(y, preds, BASELINE, {"season": season_of(y.index)})

# 3b. Anomaly target: depth back in cm (cycle_cm + z * sigma_cm of the well fit, clipped to the physical range like the
#    raw pipeline) for the predictions and the climatology; metrics and bootstrap in cm, comparable with the raw iteration.
if anomaly_target:
    cycle_cm, sigma_cm = load_target_cycle(cfg.target_cycle_path(SITE))
    range_cm = cfg.SITES[SITE]["physical_range_cm"]
    y_cm = depth_from_anomaly(y, cycle_cm, sigma_cm)   # observed depth: no clip
    preds_cm = depth_from_anomaly(preds, cycle_cm, sigma_cm, range_cm)
    oof_cm = y_cm.rename("observed").to_frame().join(preds_cm)
    oof_metrics_cm = metrics_table(y_cm, preds_cm, BASELINE, {"season": season_of(y.index)})
    boot_cm = block_bootstrap(y_cm, preds_cm, BASELINE, cfg.BOOTSTRAP_BLOCK_DAYS, cfg.N_BOOTSTRAP, cfg.BOOTSTRAP_LEVEL, cfg.SEED)
    by_fold_cm = pd.DataFrame([{"model": m, "fold": k, **metrics(y_cm.iloc[test], preds_cm[m].iloc[test], preds_cm[BASELINE].iloc[test])}
                               for m in preds_cm for k, (_, test) in enumerate(splits, start=1)]).set_index(["model", "fold"])
    summary_cm = summarize_folds(by_fold_cm)

# 4. Block-bootstrap intervals of the pooled RMSE, ME and skill (paired between models).
boot = block_bootstrap(y, preds, BASELINE, cfg.BOOTSTRAP_BLOCK_DAYS, cfg.N_BOOTSTRAP, cfg.BOOTSTRAP_LEVEL, cfg.SEED)

# 5. Save the tables and the figures.
save_table(pd.concat(tuning, ignore_index=True).set_index("model"), out_dir / "tuning.csv")
save_table(oof, out_dir / "oof_predictions.csv")
save_table(by_fold, out_dir / "by_fold_metrics.csv")
save_table(summary, out_dir / "by_fold_metrics_summary.csv")
save_table(oof_metrics.set_index("model"), out_dir / "oof_predictions_metrics.csv")
save_table(boot, out_dir / "bootstrap_metrics.csv")
if anomaly_target:
    save_table(oof_cm, out_dir / "oof_predictions_cm.csv")
    save_table(by_fold_cm, out_dir / "by_fold_metrics_cm.csv")
    save_table(summary_cm, out_dir / "by_fold_metrics_summary_cm.csv")
    save_table(oof_metrics_cm.set_index("model"), out_dir / "oof_predictions_metrics_cm.csv")
    save_table(boot_cm, out_dir / "bootstrap_metrics_cm.csv")
label = "depth anomaly z" if anomaly_target else "depth (cm)"
oof_predictions_plot(oof, f"{tag}: hv_blocks out-of-fold predictions", label).savefig(out_dir / "oof_predictions.png", dpi=150)
by_fold_boxplot(by_fold, BASELINE, f"{tag}: metrics by hv_blocks fold ({len(splits)} folds)", unit).savefig(
    out_dir / "by_fold_boxplot.png", dpi=150)
season_metrics_plot(oof_metrics, BASELINE, f"{tag}: pooled out-of-fold metrics by season (hv_blocks)", unit).savefig(
    out_dir / "oof_predictions_metrics.png", dpi=150)
bootstrap_ci_plot(boot, BASELINE, f"{tag}: hv_blocks out-of-fold (block bootstrap, {cfg.BOOTSTRAP_BLOCK_DAYS}-day blocks, "
                  f"{cfg.BOOTSTRAP_LEVEL:.0%} interval)", unit).savefig(out_dir / "bootstrap_metrics.png", dpi=150)
taylor_plot(oof_metrics[oof_metrics["stratum"] == "all"], y.std(ddof=0),
            f"{tag}: Taylor diagram, hv_blocks out-of-fold", unit).savefig(out_dir / "taylor.png", dpi=150)
if anomaly_target:   # the same figures in cm (reconstructed depth)
    oof_predictions_plot(oof_cm, f"{tag}: hv_blocks out-of-fold predictions (cm, from z)").savefig(out_dir / "oof_predictions_cm.png", dpi=150)
    by_fold_boxplot(by_fold_cm, BASELINE, f"{tag}: metrics by hv_blocks fold, in cm").savefig(out_dir / "by_fold_boxplot_cm.png", dpi=150)
    season_metrics_plot(oof_metrics_cm, BASELINE, f"{tag}: pooled out-of-fold metrics by season, in cm").savefig(
        out_dir / "oof_predictions_metrics_cm.png", dpi=150)
    bootstrap_ci_plot(boot_cm, BASELINE, f"{tag}: hv_blocks out-of-fold in cm (block bootstrap)").savefig(out_dir / "bootstrap_metrics_cm.png", dpi=150)
    taylor_plot(oof_metrics_cm[oof_metrics_cm["stratum"] == "all"], y_cm.std(ddof=0), f"{tag}: Taylor diagram in cm").savefig(
        out_dir / "taylor_cm.png", dpi=150)

# 6. Summary. Then edit MODEL and MODEL_PARAMS in config.py with date and reason.
print(f"{SITE}: iteration {cfg.ITERATION}, target in {unit}")
print(f"{SITE}: {len(X)} development rows ({X.index.min().date()} to {X.index.max().date()}), "
      f"columns {decisions['FINAL_COLUMNS']}, {len(splits)} hv_blocks folds (v={hv_v}, h={hv_h})")
print("best parameters:", {k: {p.removeprefix('model__regressor__'): v for p, v in b.items()} for k, b in best_params.items()})
print("by fold (mean / std):\n", summary.round(3).to_string())
print("rmse by fold:\n", by_fold["rmse"].unstack("fold").round(2).to_string())
print(boot.round(3).to_string())
print("skill by season:\n", oof_metrics.pivot_table(index="model", columns="group", values="skill", sort=False).round(2).to_string())
if anomaly_target:
    print("\nIN CM (depth = cycle_cm + z * sigma_cm, clipped to the physical range):")
    print("by fold (mean / std):\n", summary_cm.round(3).to_string())
    print(boot_cm.round(3).to_string())
    print("pooled out-of-fold metrics:\n", oof_metrics_cm[oof_metrics_cm["stratum"] == "all"].round(3).to_string())
    print("skill by season:\n", oof_metrics_cm.pivot_table(index="model", columns="group", values="skill", sort=False).round(2).to_string())
