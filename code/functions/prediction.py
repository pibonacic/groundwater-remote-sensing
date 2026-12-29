"""Predictions of the final model over the whole satellite series and their uncertainty.

Two sources of uncertainty, combined by simulation:
- model: an ensemble of the pipeline refit on block-bootstrap resamples of the training days (blocks of consecutive
  days keep the autocorrelation), so its spread says how much the fit depends on which days happened to be observed;
- prediction error: out-of-fold hv_blocks residuals (pred - obs), each split into the bias of its validation block (the
  mean residual of the block) and the daily deviation from it. The model does not follow slow changes of the level, so
  its errors last for months: the bias is drawn from all the blocks and kept for a whole calendar year, and the
  deviation is drawn every day from the residuals of the same season.
Each member is simulated n_draws times: simulated depth = member - bias of the year - deviation of the day.
Quantiles over the members x n_draws simulations of a day give the median and the central prediction intervals; their
coverage is checked on a holdout (coverage_table). The intervals assume errors like those of the observed period, and
there are only as many biases to draw from as hv_blocks folds.
"""
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.base import clone

from functions.features import season_of
from functions.models import SeasonalClimatology
from functions.evaluation import _bootstrap_blocks, compare

CALENDAR_COLUMNS = ("sin_doy", "cos_doy")   # always inside the training range; not checked for extrapolation


def _fit_member(pipeline, X, y, rows, seed, X_new):
    model = clone(pipeline)
    model.set_params(**{k: seed for k in model.get_params() if k.endswith("random_state")})
    return model.fit(X.iloc[rows], y.iloc[rows]).predict(X_new)


def bootstrap_ensemble(pipeline, X, y, X_new, n, block_days, seed, n_jobs=-1):
    """Predictions on X_new (days x n members) of the pipeline refit on n block-bootstrap resamples of (X, y).

    The training days are cut into blocks of block_days consecutive days and the blocks are drawn with replacement
    (_bootstrap_blocks, as the bootstrap of the metrics); member b uses the random state seed + b.
    """
    block, counts, draws = _bootstrap_blocks(X.index, block_days, n, seed)
    rows_of = [np.flatnonzero(block == k) for k in range(len(counts))]
    preds = Parallel(n_jobs=n_jobs)(
        delayed(_fit_member)(pipeline, X, y, np.concatenate([rows_of[k] for k in draw]), seed + b, X_new)
        for b, draw in enumerate(draws))
    return pd.DataFrame(np.column_stack(preds), index=X_new.index)


def oof_residuals(pipeline, X, y, splits):
    """Out-of-fold residuals (pred - obs) of the pipeline on the hv_blocks folds, with the season and the fold (block)
    of each day, the bias (mean residual of the block) and the deviation (residual - bias)."""
    _, oof = compare({"climatology": SeasonalClimatology(), "model": pipeline}, X, y, splits, "climatology")
    table = pd.DataFrame({"residual": oof["model"] - oof["observed"], "season": season_of(y.index)})
    for k, (_, test) in enumerate(splits, start=1):
        table.loc[y.index[test], "block"] = k
    table["block"] = table["block"].astype(int)
    table["bias"] = table.groupby("block")["residual"].transform("mean")
    table["deviation"] = table["residual"] - table["bias"]
    return table


def _level_names(level):
    pct = round(level * 100)
    return f"lo{pct}", f"hi{pct}"


def _simulate_year(members, season, biases, pools, n_draws, seed, limits, probs, mean_probs):
    """Simulations of the days of one year (members: days x members array). See simulate."""
    rng = np.random.default_rng(seed)
    n_days, n_members = members.shape
    bias = rng.choice(biases, size=(n_members, n_draws))   # one bias per simulation, the same all year
    total = np.zeros((n_members, n_draws))
    quantiles, errors, example = np.empty((n_days, len(probs))), np.empty((n_days, 3)), np.empty((n_days, n_members))
    for d in range(n_days):
        error = bias + rng.choice(pools[season[d]], size=(n_members, n_draws))
        sim = np.clip(members[d][:, None] - error, *limits)
        total += sim
        quantiles[d] = np.quantile(sim, probs)
        errors[d] = error.min(), np.median(error), error.max()
        example[d] = sim[:, 0]
    return quantiles, errors, example, np.quantile(total / n_days, mean_probs)


def simulate(members, residuals, n_draws, seed, limits, levels, mean_level, n_jobs=-1):
    """Simulated depth = member - bias of the year - deviation of the day, n_draws times per member, clipped to limits.

    residuals is the table of oof_residuals: the bias is drawn from the biases of all the blocks (each block with the
    same probability) once per simulation and calendar year; the deviation is drawn every day from the days of the
    same season (from all the days if the season has none). The simulations are summarized day by day and never kept
    (days x members x n_draws values); each year has its own random stream (seed, year). Returns
    - quantiles: median and central intervals (lo{pct} / hi{pct} for each level) of each day over all the simulations;
    - errors: min, median and max of the errors (bias + deviation) drawn for each day;
    - example: the first simulation of each member (same shape as members);
    - mean_interval: central interval (lo, hi) of level mean_level of the mean depth of each year.
    """
    biases = residuals.groupby("block")["bias"].first().to_numpy()
    season = season_of(members.index).to_numpy()
    pools = {s: residuals.loc[residuals["season"] == s, "deviation"].to_numpy() for s in pd.unique(season)}
    pools = {s: pool if len(pool) else residuals["deviation"].to_numpy() for s, pool in pools.items()}
    names, probs = ["median"], [0.5]
    for level in levels:
        names += _level_names(level)
        probs += [(1 - level) / 2, 1 - (1 - level) / 2]
    mean_probs = [(1 - mean_level) / 2, 1 - (1 - mean_level) / 2]
    year = members.index.year.to_numpy()
    years = np.unique(year)
    results = Parallel(n_jobs=n_jobs)(
        delayed(_simulate_year)(members.to_numpy()[year == a], season[year == a], biases, pools, n_draws, [seed, int(a)],
                                limits, probs, mean_probs) for a in years)
    order = np.concatenate([np.flatnonzero(year == a) for a in years])

    def join(k, columns):
        return pd.DataFrame(np.concatenate([r[k] for r in results]), index=members.index[order],
                            columns=columns).reindex(members.index)

    return (join(0, names), join(1, ["min", "median", "max"]), join(2, members.columns),
            pd.DataFrame([r[3] for r in results], index=pd.Index(years, name="year"), columns=["lo", "hi"]))


def residual_ranges(residuals):
    """Min, median and max of the out-of-fold residuals of each season."""
    return residuals.groupby("season", observed=True)["residual"].agg(["count", "min", "median", "max"]).rename(
        columns={"count": "n"})


def daily_ranges(members, errors):
    """For each day, the min, median and max over the members of their prediction and over the simulations of the
    drawn error (errors of simulate)."""
    stats = {"min": "min", "median": "median", "max": "max"}
    return pd.DataFrame({f"member_{k}": getattr(members, f)(axis=1) for k, f in stats.items()}).join(
        errors.add_prefix("residual_"))


def outside_training_range(X_train, X_new, columns):
    """Number of columns (calendar columns aside) of each day of X_new outside the [min, max] of X_train."""
    columns = [c for c in columns if c not in CALENDAR_COLUMNS]
    lo, hi = X_train[columns].min(), X_train[columns].max()
    return ((X_new[columns] < lo) | (X_new[columns] > hi)).sum(axis=1).rename("n_outside")


def coverage_table(y, quantiles, levels, strata):
    """Empirical coverage, mean width and interval score of each interval on the observed days y.

    strata maps a name to a boolean mask over y.index (e.g. all / extrapolates / inside). The interval score is the
    width plus 2 / (1 - level) times the distance to the interval when the observation falls outside (lower = better).
    """
    rows = []
    for name, mask in strata.items():
        obs, q = y[mask], quantiles.loc[y.index[mask]]
        for level in levels:
            lo, hi = (q[c] for c in _level_names(level))
            alpha = 1 - level
            score = (hi - lo) + 2 / alpha * ((lo - obs).clip(lower=0) + (obs - hi).clip(lower=0))
            rows.append({"stratum": name, "level": level, "n": int(mask.sum()),
                         "coverage": ((obs >= lo) & (obs <= hi)).mean() if mask.any() else np.nan,
                         "mean_width": (hi - lo).mean(), "interval_score": score.mean()})
    return pd.DataFrame(rows)


def annual_summary(pred, members, residuals, mean_interval, n_outside, threshold, level, limits):
    """One row per year of the point prediction pred: days predicted, mean / min / max depth, date of the
    shallowest level, days shallower than threshold (days_shallower: depth < threshold) and share of days that extrapolate.

    The interval of the mean comes from the simulations (mean_interval of simulate). Those of min, max and
    days_shallower use every member - bias of a block, without the daily deviations: drawn independently day by day,
    they would exaggerate the extremes of the year."""
    probs = [(1 - level) / 2, 1 - (1 - level) / 2]
    biases = residuals.groupby("block")["bias"].first().to_numpy()
    stats = {"min": lambda d: d.min(axis=0), "max": lambda d: d.max(axis=0),
             "days_shallower": lambda d: (d < threshold).sum(axis=0)}
    rows = []
    for year, days in pred.groupby(pred.index.year).groups.items():
        p = pred[days]
        shifted = np.clip(members.loc[days].to_numpy()[:, :, None] - biases, *limits)   # days x members x blocks
        row = {"year": year, "n_days": len(p), "date_shallowest": p.idxmin().date(),
               "pct_extrapolates": 100 * (n_outside[days] > 0).mean(), "mean": p.mean(),
               "mean_lo": mean_interval.loc[year, "lo"], "mean_hi": mean_interval.loc[year, "hi"]}
        for name, f in stats.items():
            lo, hi = np.quantile(f(shifted), probs)
            row |= {name: f(p.to_numpy()), f"{name}_lo": lo, f"{name}_hi": hi}
        rows.append(row)
    return pd.DataFrame(rows).set_index("year")
