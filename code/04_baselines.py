"""Steps 5-6: hv_blocks folds and the reference model (monthly climatology). Metrics are computed in 05."""
import config as cfg
from functions.data import save_table
from functions.features import depth_from_anomaly, load_development, load_target_cycle, season_of
from functions.models import SeasonalClimatology
from functions.plots import oof_predictions_plot, splits_plot
from functions.evaluation import compare, hv_block_splits, hv_blocks_table, metrics_table

SITE = cfg.site_override("sdh1")   # GW_SITE overrides it (batch runs)
hv_v, hv_h = cfg.SITES[SITE]["hv_v"], cfg.SITES[SITE]["hv_h"]   # hv_blocks folds of this site

out_dir = cfg.out_dir(SITE, "04_baselines")

# 1. Load the development period only (the holdout is never loaded here).
X, y = load_development(cfg.processed_path("development", SITE))

# 2. hv_blocks folds: consecutive validation blocks of hv_v days from the first day (the last one absorbs the
#    remainder), hv_h days dropped from the training set on each side of the block.
splits = hv_block_splits(X.index, hv_v, hv_h)
blocks = hv_blocks_table(X.index, splits)

# 3. Reference model: mean depth per calendar month of the training days. Any later model has to beat it.
_, oof = compare({"climatology": SeasonalClimatology()}, X, y, splits, "climatology")

# 3b. Anomaly target (z): the climatology is of z; also back to cm (depth = cycle_cm + z * sigma_cm of the well fit, clipped
#    to the physical range like the raw pipeline) to compare it with the raw iteration.
anomaly_target = cfg.target_is_anomaly()
unit = "z" if anomaly_target else "cm"
if anomaly_target:
    cycle_cm, sigma_cm = load_target_cycle(cfg.target_cycle_path(SITE))
    oof_cm = depth_from_anomaly(oof, cycle_cm, sigma_cm, cfg.SITES[SITE]["physical_range_cm"])
    oof_cm["observed"] = depth_from_anomaly(y, cycle_cm, sigma_cm)   # observed depth: no clip
    oof_metrics_cm = metrics_table(oof_cm["observed"], oof_cm.drop(columns="observed"), "climatology",
                                   {"season": season_of(y.index)})

# 4. Save the folds and the out-of-fold predictions of the climatology, with their figures.
save_table(blocks, out_dir / "splits.csv")
save_table(oof, out_dir / "oof_predictions.csv")
if anomaly_target:
    save_table(oof_cm, out_dir / "oof_predictions_cm.csv")
    save_table(oof_metrics_cm.set_index("model"), out_dir / "oof_predictions_metrics_cm.csv")
tag = SITE if cfg.ITERATION == "raw" else f"{SITE} [{cfg.ITERATION}]"
splits_plot(blocks, y, f"{tag}: hv_blocks folds (v = {hv_v}, h = {hv_h} days)",
            "depth anomaly z" if anomaly_target else "depth (cm)").savefig(out_dir / "splits.png", dpi=150)
oof_predictions_plot(oof, f"{tag}: hv_blocks out-of-fold predictions of the climatology" + (" (z)" if anomaly_target else ""),
                     "depth anomaly z" if anomaly_target else "depth (cm)").savefig(out_dir / "oof_predictions.png", dpi=150)

# 5. Summary.
print(f"{SITE}: iteration {cfg.ITERATION}, target in {unit}")
print(f"{SITE}: {len(X)} development rows, {len(splits)} hv_blocks folds (v={hv_v}, h={hv_h})")
print(blocks.to_string())
if anomaly_target:
    print("climatology out-of-fold metrics in cm (reconstructed):\n", oof_metrics_cm[oof_metrics_cm["stratum"] == "all"].round(3).to_string())
