"""Validation of the modeled water table against independent data. A harmonic seasonal cycle with a standardized anomaly
(shared by both parts) is used first; then the Collahuasi wells (daily cleaning with robust outliers, harmonic and
monthly-median seasonal cycles, robust anomalies, Spearman against the centered rolling median of the predictions) and
the CHIRPS rain (accumulations, Standardized Precipitation Index, monthly level z-score, lagged correlations with Gao
et al. p-values, surrogate-series tests and slopes)."""
import numpy as np
import pandas as pd
from scipy.stats import gamma as gamma_dist, kstest, norm, spearmanr
from scipy.stats import t as t_dist


# ---------------------------------------------------------------- harmonic seasonal cycle and standardized anomaly
ABS_TO_SD = np.sqrt(np.pi / 2)   # standard deviation of a normal variable from the mean of its absolute value


def design_matrix(t, k, period_days=365.25):
    """Columns 1, cos(2 pi j t / P), sin(2 pi j t / P) for j = 1..k (t in days)."""
    columns = [np.ones_like(t)]
    for j in range(1, k + 1):
        w = 2 * np.pi * j * t / period_days
        columns += [np.cos(w), np.sin(w)]
    return np.column_stack(columns)


def fit_harmonic(t, y, k, k_sigma, period_days=365.25, sigma_floor=0.1):
    """Seasonal mean curve of y (least squares on k harmonics, no trend) and seasonal scale of its residual: sigma is
    sqrt(pi / 2) times the harmonic fit (k_sigma harmonics) of the absolute residual, never below sigma_floor times
    the global standard deviation of the residual."""
    coef = np.linalg.lstsq(design_matrix(t, k, period_days), y, rcond=None)[0]
    resid = y - design_matrix(t, k, period_days) @ coef
    sigma_global = float(np.std(resid, ddof=1))
    coef_sigma = np.linalg.lstsq(design_matrix(t, k_sigma, period_days), np.abs(resid), rcond=None)[0]
    return {"k": k, "k_sigma": k_sigma, "period_days": period_days, "coef": coef, "coef_sigma": coef_sigma,
            "sigma_global": sigma_global, "floor": sigma_floor * sigma_global}


def predict_harmonic(model, t):
    """(seasonal curve, seasonal sigma, number of days with sigma at the floor) of a fit_harmonic model at days t."""
    curve = design_matrix(t, model["k"], model["period_days"]) @ model["coef"]
    raw = ABS_TO_SD * (design_matrix(t, model["k_sigma"], model["period_days"]) @ model["coef_sigma"])
    return curve, np.maximum(raw, model["floor"]), int((raw < model["floor"]).sum())


def aggregate(s, min_coverage):
    """Monthly mean (month-end index) of a daily series; months whose coverage (days with a value over the days of the
    calendar month, also at the ends) is below min_coverage are dropped. Returns (kept, dropped) tables."""
    res = s.resample("ME")
    out = pd.DataFrame({"mean": res.mean(), "n_days": res.count()})
    out["coverage"] = out["n_days"] / out.index.days_in_month
    keep = (out["coverage"] >= min_coverage - 1e-12) & out["mean"].notna()
    return out[keep].copy(), out[~keep].copy()


def analyze_anomalies(daily, k=3, k_sigma=3, period_days=365.25, sigma_floor=0.1, min_coverage=0.8):
    """Standardized anomaly of a daily level series (m): z = (level - seasonal curve) / seasonal sigma (fit_harmonic),
    and its monthly mean on the months with enough coverage. Returns a dict: table (daily level, curve, anomaly,
    sigma, z), z (daily), zm (monthly z), zm_table, model, sigma_global, n_floor, sd_z (by calendar month), n, n_eff
    (effective size from the lag-1 autocorrelation of the anomaly), first, last."""
    idx = daily.index
    t = (idx - idx[0]).days.to_numpy().astype(float)
    y = daily.to_numpy()
    model = fit_harmonic(t, y, k, k_sigma, period_days, sigma_floor)
    curve, sigma, n_floor = predict_harmonic(model, t)
    resid = y - curve
    z = pd.Series(resid / sigma, index=idx)
    table = pd.DataFrame({"level_m": y, "seasonal_curve_m": curve, "anomaly_m": resid, "seasonal_sigma_m": sigma,
                          "z": z.to_numpy()}, index=idx)
    full = pd.Series(resid, index=idx).reindex(pd.date_range(idx.min(), idx.max(), freq="D"))
    r1 = float(full.autocorr(lag=1))
    zm_table, _ = aggregate(z, min_coverage)
    return {"table": table, "z": z, "zm": zm_table["mean"].rename("z_monthly"), "zm_table": zm_table, "model": model,
            "sigma_global": model["sigma_global"], "n_floor": n_floor, "sd_z": z.groupby(idx.month).std(),
            "n": len(y), "n_eff": len(y) * (1 - r1) / (1 + r1), "first": idx.min(), "last": idx.max()}


# ---------------------------------------------------------------- wells: altitude, cleaning, cycles and Spearman
def site_altitude(depth_cm, surface):
    """Altitude of the water table (m a.s.l.) of a site or well with surface altitude surface (m a.s.l.). Rounded to
    1e-6 m so float noise does not break ties that depth has (ranks must match)."""
    return (surface - depth_cm / 100).round(6)


def load_wells(path, unit_to_cm):
    """Daily depth of every well as a long table (well, date, depth_cm; positive below the surface): NaN levels are
    dropped and the duplicate visits of a day are reduced to their median."""
    wells = pd.read_csv(path, usecols=["BHID", "DATE", "WATER_LEVEL"], parse_dates=["DATE"]).dropna(subset=["WATER_LEVEL"])
    daily = wells.groupby(["BHID", "DATE"])["WATER_LEVEL"].median() * unit_to_cm
    return daily.rename("depth_cm").reset_index().rename(columns={"BHID": "well", "DATE": "date"})


def robust_outliers(s, rz_max):
    """True where |x - median| / (1.4826 * MAD) > rz_max. With MAD == 0 nothing is flagged (no division by zero)."""
    dev = s - s.median()
    mad = dev.abs().median()
    if mad == 0:
        return pd.Series(False, index=s.index)
    return dev.abs() / (1.4826 * mad) > rz_max


def flag_outliers(wells, rz_max):
    """The table of load_wells with the boolean column outlier (robust_outliers of each well)."""
    flags = wells.groupby("well", sort=False)["depth_cm"].transform(lambda s: robust_outliers(s, rz_max))
    return wells.assign(outlier=flags.astype(bool))


def well_days(index, t0):
    """Days since t0 of a date index (the time of the well cycles)."""
    return (index - t0).days.to_numpy(float)


def fit_well_harmonic(clean, t0, k):
    """OLS coefficients of k annual harmonics, without trend, of a well's depth (series indexed by date)."""
    return np.linalg.lstsq(design_matrix(well_days(clean.index, t0), k), clean.to_numpy(float), rcond=None)[0]


def well_harmonic(index, coef, t0, k):
    """Harmonic cycle of a well (fit_well_harmonic) on the dates of index."""
    return pd.Series(design_matrix(well_days(index, t0), k) @ coef, index=index)


def well_monthly_median(clean):
    """Median depth of each calendar month (1-12) of a well."""
    return clean.groupby(clean.index.month).median()


def well_month_curve(index, monthly):
    """The monthly median cycle (well_monthly_median) on the dates of index."""
    return pd.Series(monthly.reindex(index.month).to_numpy(), index=index)


def robust_sigma(resid):
    """Constant sigma of a residual: sqrt(pi / 2) times the mean of |r| winsorized at 3 MAD."""
    r = np.asarray(resid, float)
    mad = 1.4826 * np.median(np.abs(r - np.median(r)))
    return ABS_TO_SD * np.mean(np.minimum(np.abs(r), 3 * mad))


def month_position(index):
    """Continuous position within the calendar months of a date index (1 = middle of January, 12 = middle of December)."""
    return index.month + (index.day - 0.5) / index.days_in_month - 0.5


def spearman_windows(well_series, pred_daily, windows, min_n):
    """Spearman between each visit of a well (series indexed by date) and the median of the daily predictions in a
    window centered on the visit (rolling over the given number of days, complete windows only), for each window of
    windows (name -> days). Rows: window, n, rho, p, first, last. rho and p only with n >= min_n and a non-constant
    well and prediction, else NaN (n is kept)."""
    rows = []
    for name, days in windows.items():
        pw = pred_daily.rolling(days, center=True, min_periods=days).median().reindex(well_series.index)
        pair = pd.DataFrame({"well": well_series, "pred": pw}).dropna()
        valid = len(pair) >= min_n and pair.nunique().min() > 1
        rho, p = spearmanr(pair["well"], pair["pred"]) if valid else (float("nan"), float("nan"))
        rows.append({"window": name, "n": len(pair), "rho": rho, "p": p, "first": pair.index.min(),
                     "last": pair.index.max()})
    return pd.DataFrame(rows)


def load_manual(path):
    """Manual measurements of the user (depth from the ground, suelo_a_agua_cm; negative: water above the ground) as
    date, well, depth_cm. A measurement is labeled by its Collahuasi id, or by the field id when the well has none
    or is a second tube ("(2)")."""
    manual = pd.read_excel(path).dropna(subset=["suelo_a_agua_cm"])
    return pd.DataFrame({
        "date": manual["fecha"],
        "well": manual["id_collahuasi"].where((manual["id_collahuasi"] != "no_id") & ~manual["id"].str.contains(r"\("),
                                              manual["id"]),
        "depth_cm": manual["suelo_a_agua_cm"],
    })


# ---------------------------------------------------------------- rain: loading and accumulation
def load_precip(path):
    """Daily CHIRPS rain (mm) as a Series named precip_mm with a complete daily index."""
    return (pd.read_csv(path, usecols=["date", "daily_pp"])
            .assign(date=lambda d: pd.to_datetime(d["date"], format="%Y-%m-%d"))
            .set_index("date")["daily_pp"].rename("precip_mm").sort_index().asfreq("D"))


def accumulate_daily(precip, windows):
    """Rain accumulated over the trailing windows (label -> days), ending on each day, only complete windows."""
    return pd.DataFrame({f"precip_{w}_mm": precip.rolling(d, min_periods=d).sum() for w, d in windows.items()})


# ---------------------------------------------------------------- labels shared by the rain tables and figures
SCENARIOS = ("all months", "without Jan–Mar")   # the month of the level z (t) is dropped in the second one
GENERATORS = ("AR(1)", "FFT phase")             # surrogate series generators
SCENARIOS_DAILY = ("all months", "Jan–Mar only")   # scenarios of the daily SPI-15d: every day, or only the days of Jan–Mar


def scenario_masks(dates, excluded_months):
    """Boolean mask of the months kept by each scenario (SCENARIOS -> array over dates)."""
    return {SCENARIOS[0]: np.ones(len(dates), bool), SCENARIOS[1]: ~np.isin(dates.month, excluded_months)}


def daily_scenario_masks(dates, months):
    """Boolean mask of the days kept by each daily scenario (SCENARIOS_DAILY -> array over dates): all, or only these months."""
    return {SCENARIOS_DAILY[0]: np.ones(len(dates), bool), SCENARIOS_DAILY[1]: np.isin(dates.month, months)}


# ---------------------------------------------------------------- C1. SPI of the monthly rain
def monthly_rain(daily):
    """Monthly rain totals (mm), month-end index; a month with any missing day is NaN."""
    res = daily.resample("ME")
    count, total = res.count(), res.sum()
    monthly = total.where(count == count.index.days_in_month)
    return monthly.reindex(pd.date_range(count.index.min(), count.index.max(), freq="ME")).rename("rain_mm")


def _gamma_spi(values, x, zero_mm, clip, min_nonzero):
    """Gamma fit and SPI of the accumulations x from the reference values (shared by spi_month and spi_doy): maximum
    likelihood with location 0 on the non-zero values (> zero_mm) plus the mass at zero of Stagge et al. (2015): with n
    values, n0 zeros and G the gamma cdf, p0 = n0 / (n + 1), H = (n0 + 1) / (2 (n + 1)) for a zero accumulation and
    H = p0 + (1 - p0) G(x) otherwise; SPI = normal quantile of H, clipped to +-clip. With fewer than min_nonzero non-zero
    values there is no fit and no SPI. Returns (dict of n_ref, n_zero, alpha, beta, ks_p, spi_zero and method, SPI array)."""
    n, n0 = len(values), int((values <= zero_mm).sum())
    nonzero = values[values > zero_mm]
    row = {"n_ref": n, "n_zero": n0, "alpha": np.nan, "beta": np.nan, "ks_p": np.nan, "spi_zero": np.nan, "method": "no fit"}
    if len(nonzero) < min_nonzero:
        return row, np.full(len(x), np.nan)
    a, _, b = gamma_dist.fit(nonzero, floc=0)
    row.update(alpha=float(a), beta=float(b), method="gamma", ks_p=float(kstest(nonzero, gamma_dist(a, 0, b).cdf).pvalue))
    p0, h0 = n0 / (n + 1), (n0 + 1) / (2 * (n + 1))
    if n0 > 0:
        row["spi_zero"] = float(np.clip(norm.ppf(h0), -clip, clip))
    g = gamma_dist.cdf(x, a, 0, b)
    h = np.where(x > zero_mm, p0 + (1 - p0) * g, h0)   # with n0 = 0, p0 = 0 and H = G(x) for x > zero_mm
    return row, np.clip(norm.ppf(h), -clip, clip)


def spi_month(monthly, q, ref_years=(2002, 2025), zero_mm=0.1, clip=3.0, min_nonzero=10):
    """SPI-q of a monthly rain series, one gamma per calendar month fitted on the reference years (_gamma_spi). A month
    with fewer than min_nonzero non-zero values has no fit and no SPI. Returns (SPI Series, list of parameter rows)."""
    acc = monthly.rolling(q, min_periods=q).sum()   # accumulation over the q trailing months
    spi = pd.Series(np.nan, index=monthly.index, name=f"SPI_{q}")
    y0, y1 = ref_years
    rows = []
    for m in range(1, 13):
        in_month = acc.index.month == m
        in_ref = in_month & (acc.index.year >= y0) & (acc.index.year <= y1) & acc.notna().to_numpy()
        x = acc[in_month & acc.notna().to_numpy()]
        row, spi_x = _gamma_spi(acc[in_ref].to_numpy(), x.to_numpy(), zero_mm, clip, min_nonzero)
        spi[x.index] = spi_x
        rows.append({"q": q, "month": m} | row)
    return spi, rows


def spi_table(monthly, qs, ref_years=(2002, 2025), zero_mm=0.1, clip=3.0, min_nonzero=10):
    """SPI of every window q in qs: (DataFrame rain_mm + SPI_q, DataFrame of the gamma parameters of every q and month)."""
    columns, rows = {"rain_mm": monthly}, []
    for q in qs:
        columns[f"SPI_{q}"], q_rows = spi_month(monthly, q, ref_years, zero_mm, clip, min_nonzero)
        rows += q_rows
    return pd.DataFrame(columns), pd.DataFrame(rows)


# ---------------------------------------------------------------- C1b. daily SPI-15d with a gamma per day of year
def spi_doy(acc, ref_years=(2002, 2025), half_window=7, zero_mm=0.1, clip=3.0, min_nonzero=10):
    """Daily SPI of a trailing accumulation acc (Series with a daily index, e.g. the 15-day rain), one gamma per day of year
    d = 1..365 fitted (_gamma_spi) on the values of the reference years whose day of year lies within +-half_window days of d
    (circular around the year end). 29 Feb counts as day 365 (the day of year is min(dayofyear, 365)). Returns (SPI Series,
    DataFrame of the gamma parameters per day of year)."""
    doy = np.minimum(acc.index.dayofyear.to_numpy(), 365)
    valid = acc.notna().to_numpy()
    in_ref = (acc.index.year >= ref_years[0]) & (acc.index.year <= ref_years[1]) & valid
    spi = pd.Series(np.nan, index=acc.index, name="SPI_15d")
    rows = []
    for d in range(1, 366):
        dist = np.abs(doy - d)
        dist = np.minimum(dist, 365 - dist)   # circular distance in days
        day = (doy == d) & valid
        row, spi_x = _gamma_spi(acc[in_ref & (dist <= half_window)].to_numpy(), acc[day].to_numpy(), zero_mm, clip, min_nonzero)
        spi[day] = spi_x
        rows.append({"doy": d} | row)
    return spi, pd.DataFrame(rows)


def daily_lag0_correlations(spi, z, months):
    """Lag-0 correlations of the daily SPI with the daily z in the scenarios SCENARIOS_DAILY (all days; the days of months):
    n, Spearman rho, Pearson r and one-sided Gao p (H1: > 0) of both, with delta = [1 + 2 sum_{j=1..M} ((n - j) / n)
    rho_xx(j) rho_yy(j)]^-1, M = n // 4, rho_xx / rho_yy the biased ACF of the whole complete daily SPI / z series,
    nu = n delta - 2. Returns a list of dicts (one per scenario)."""
    d = pd.concat([spi.rename("x"), z.rename("z")], axis=1).dropna()
    acf_x, acf_y = spi.dropna().to_numpy(), z.dropna().to_numpy()
    out = []
    for scenario, keep in daily_scenario_masks(d.index, months).items():
        e = d[keep]
        n = len(e)
        m = max(1, n // 4)
        delta = gao_delta(n, biased_acf(acf_x, m), biased_acf(acf_y, m), m)
        nu = n * delta - 2
        rho, r = float(spearmanr(e["x"], e["z"]).statistic), float(np.corrcoef(e["x"], e["z"])[0, 1])
        out.append({"scenario": scenario, "n": n, "spearman": rho, "pearson": r, "delta": delta, "nu": nu, "M": m,
                    "p_gao_spearman": p_one_sided(rho, nu), "p_gao_pearson": p_one_sided(r, nu)})
    return out


# ---------------------------------------------------------------- C2. monthly z-score of the water table level
# (design_matrix, fit_harmonic, predict_harmonic, aggregate, analyze_anomalies and ABS_TO_SD live in the shared section
# at the top of this module, since step 9 uses them first)


def contiguous_window(zm, index):
    """Monthly z on the SPI index, cut to its first and last month with a value: (values, month-end dates, slice)."""
    y = zm.reindex(index).to_numpy(float)
    ok = np.flatnonzero(np.isfinite(y))
    window = slice(ok[0], ok[-1] + 1)
    return y[window], index[window], window


def lagged_grid(spi, qs, ks, window):
    """Array (len(qs), len(ks), T): SPI_q(t - k) on the months of window (a slice of the SPI index)."""
    return np.stack([np.stack([spi[f"SPI_{q}"].shift(k).to_numpy()[window] for k in ks]) for q in qs])


# ---------------------------------------------------------------- correlations and Gao et al. (2024) p-value
def _corr_block(X, y2):
    """Pearson r and pair count of X[iq, ik, :] against every row of y2 (S, T), NaN pairs masked."""
    mask = np.isfinite(X)[None] & np.isfinite(y2)[:, None, None, :]
    xz = np.where(np.isfinite(X), X, 0.0)[None]
    yz = np.where(np.isfinite(y2), y2, 0.0)[:, None, None, :]
    n = mask.sum(-1)
    with np.errstate(invalid="ignore", divide="ignore"):
        mx = (xz * mask).sum(-1) / n
        my = (yz * mask).sum(-1) / n
        dx = (xz - mx[..., None]) * mask
        dy = (yz - my[..., None]) * mask
        r = (dx * dy).sum(-1) / np.sqrt((dx ** 2).sum(-1) * (dy ** 2).sum(-1))
    return np.where(n >= 3, r, np.nan), n


def corr_grid(X, y, chunk=2000):
    """Pearson r of X[iq, ik, :] against y with pairwise NaN masking. y is (T,) or (S, T) (surrogates, correlated chunk
    rows at a time to bound memory). Returns (R, N) of shape (nq, nk) or (S, nq, nk); r is NaN where n < 3 or a
    variance is zero."""
    y2 = np.atleast_2d(y)
    blocks = [_corr_block(X, y2[i:i + chunk]) for i in range(0, len(y2), chunk)]
    r, n = np.concatenate([b[0] for b in blocks]), np.concatenate([b[1] for b in blocks])
    return (r[0], n[0]) if y.ndim == 1 else (r, n)


def biased_acf(x, nlag):
    """Sample autocorrelation (biased, divides by N) of x without its NaN, lags 0..nlag."""
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    n = len(x)
    d = x - x.mean()
    c = np.array([d[:n - k] @ d[k:] / n if k < n else 0.0 for k in range(nlag + 1)])
    return c / c[0]


def gao_delta(n, rho_x, rho_y, M):
    """Reduction factor of Gao et al. (2024), [1 + 2 sum_{k=1..M} ((n - k) / n) rho_xx(k) rho_yy(k)]^-1; 1 when the
    denominator is <= 0; limited to [3 / n, 1]."""
    ks = np.arange(1, M + 1)
    den = 1 + 2 * np.sum(((n - ks) / n) * rho_x[ks] * rho_y[ks])
    delta = 1.0 if den <= 0 else 1.0 / den
    return float(min(1.0, max(delta, 3.0 / n)))


def p_one_sided(r, nu):
    """One-sided p (H1: r > 0) of a correlation r with nu degrees of freedom (Student t)."""
    if not (np.isfinite(r) and nu > 0):
        return np.nan
    if abs(r) >= 1:
        return 0.0
    return float(t_dist.sf(r * np.sqrt(nu / (1 - r ** 2)), nu))


def r_critical(nu, alpha=0.05):
    """One-sided critical r of a single cell at level alpha: t / sqrt(nu + t^2), t the 1 - alpha Student quantile."""
    t_crit = float(t_dist.ppf(1 - alpha, nu))
    return t_crit / np.sqrt(nu + t_crit ** 2)


def correlations(sx, yw, acf_x, acf_y, keep):
    """Pearson r, pair count and Gao p of every cell (q, k) of sx for the months kept by the mask keep, with the Sidak
    correction over the lags of each q (its lowest-p cell, n_i = max(1, nk * delta)). acf_x: SPI series of every q
    (whole record); acf_y: z over its whole contiguous window (before dropping months). Returns a dict of arrays
    r, n, delta, nu, M, p_gao (nq, nk) and the list sidak (ik_pmin, n_i, p_sidak per q)."""
    nq, nk = sx.shape[:2]
    r, n = corr_grid(sx, np.where(keep, yw, np.nan))
    delta, nu, M, p_gao = (np.full(r.shape, np.nan) for _ in range(4))
    for iq in range(nq):
        for ik in range(nk):
            nn = int(n[iq, ik])
            m = max(1, nn // 4)
            d = gao_delta(nn, biased_acf(acf_x[iq], m), biased_acf(acf_y, m), m)
            delta[iq, ik], nu[iq, ik], M[iq, ik] = d, nn * d - 2, m
            p_gao[iq, ik] = p_one_sided(r[iq, ik], nn * d - 2)
    sidak = []
    for iq in range(nq):
        ik = int(np.nanargmin(p_gao[iq]))
        n_i = max(nk * delta[iq, ik], 1.0)
        sidak.append({"ik_pmin": ik, "n_i": float(n_i), "p_sidak": float(1 - (1 - p_gao[iq, ik]) ** n_i)})
    return {"r": r, "n": n, "delta": delta, "nu": nu, "M": M, "p_gao": p_gao, "sidak": sidak}


def cell_correlation(x, yw, keep, acf_x):
    """Single cell (x = SPI(t - k) against z): Pearson r, n and one-sided Gao p (no Sidak correction)."""
    r, n = corr_grid(x[None, None, :], np.where(keep, yw, np.nan))
    r, nn = float(r[0, 0]), int(n[0, 0])
    m = max(1, nn // 4)
    delta = gao_delta(nn, biased_acf(acf_x, m), biased_acf(yw, m), m)
    nu = nn * delta - 2
    return {"r": r, "n": nn, "delta": delta, "nu": nu, "M": m, "p_gao": p_one_sided(r, nu)}


def lag0_correlations(spi_q, zm, excluded_months=(1, 2, 3)):
    """Descriptive same-month correlation of SPI(t) and monthly z (t) in each scenario: list of {r, n}."""
    x = spi_q.reindex(zm.index)
    ok = x.notna() & zm.notna()
    x, z = x[ok], zm[ok]
    out = []
    for keep in scenario_masks(x.index, excluded_months).values():
        out.append({"r": float(np.corrcoef(x.values[keep], z.values[keep])[0, 1]), "n": int(keep.sum())})
    return out


# ---------------------------------------------------------------- surrogate series
def ar1_surrogates(r1, mean, sd, n, n_surr, rng, nan_mask):
    """Gaussian AR(1) series (n_surr, n) with lag-1 autocorrelation r1, given mean and standard deviation; NaN where
    nan_mask."""
    s = np.zeros((n_surr, n))
    s[:, 0] = rng.standard_normal(n_surr)
    eps = rng.standard_normal((n_surr, n))
    c = np.sqrt(1 - r1 ** 2)
    for t in range(1, n):
        s[:, t] = r1 * s[:, t - 1] + c * eps[:, t]
    s = mean + sd * s
    s[:, nan_mask] = np.nan
    return s


def phase_surrogates(y, n_surr, rng):
    """Random-phase series (Prichard and Theiler 1994): the amplitudes of the rFFT and the mean of y are kept, the
    phases are drawn in [0, 2 pi) (zero at the constant term; 0 or pi at the Nyquist frequency when N is even)."""
    finite = np.isfinite(y)
    mu = y[finite].mean()
    d = np.where(finite, y, mu) - mu
    T = len(d)
    F = np.fft.rfft(d)
    phase = rng.uniform(0, 2 * np.pi, size=(n_surr, len(F)))
    phase[:, 0] = 0.0
    if T % 2 == 0:
        phase[:, -1] = rng.integers(0, 2, size=n_surr) * np.pi
    out = np.fft.irfft(np.abs(F)[None, :] * np.exp(1j * phase), n=T, axis=1) + mu
    out[:, ~finite] = np.nan
    return out


def generate_surrogates(generator, yw, n_surr, seed):
    """Surrogates of z over its whole contiguous window (generator in GENERATORS): AR(1) uses the seed, the phase
    generator seed + 1."""
    finite = np.isfinite(yw)
    values = yw[finite]
    if generator == "AR(1)":
        r1 = float(np.clip(pd.Series(yw).autocorr(1), -0.99, 0.99))
        return ar1_surrogates(r1, values.mean(), values.std(ddof=1), len(yw), n_surr, np.random.default_rng(seed), ~finite)
    return phase_surrogates(yw, n_surr, np.random.default_rng(seed + 1))


def family_test(sx, yw, keeps, n_surr, seed, chunk=2000):
    """Maximum r over the cells of sx in every surrogate (all generated first, then correlated chunk at a time), by
    generator and scenario (keeps: scenario -> month mask). Returns ({(scenario, generator): dict with iq, ik of
    the best cell, r_max, p_family = (1 + #{max_s >= r_max}) / (1 + n_surr), r_crit95 and max_s}, {generator:
    surrogates})."""
    results, surrogates = {}, {}
    for gen in GENERATORS:
        sur = generate_surrogates(gen, yw, n_surr, seed)
        surrogates[gen] = sur
        for scenario, keep in keeps.items():
            r_obs, _ = corr_grid(sx, np.where(keep, yw, np.nan))
            rr = np.where(np.isfinite(r_obs), r_obs, -9.0)
            iq, ik = np.unravel_index(int(np.argmax(rr)), rr.shape)
            r_s, _ = corr_grid(sx, np.where(keep[None, :], sur, np.nan), chunk)
            mx = np.nanmax(r_s.reshape(n_surr, -1), axis=1)
            results[(scenario, gen)] = {
                "iq": int(iq), "ik": int(ik), "r_max": float(r_obs[iq, ik]),
                "p_family": float((1 + np.sum(mx >= r_obs[iq, ik] - 1e-12)) / (1 + n_surr)),
                "r_crit95": float(np.quantile(mx, 0.95)), "max_s": mx}
    return results, surrogates


def cell_surrogate_test(x, yw, keeps, n_surr, seed, chunk=2000):
    """Single-cell surrogate test (the statistic is the r of the cell, not a maximum over cells): by (scenario,
    generator) the observed r, the r of every surrogate (r_s), the one-sided p and the 95th percentile r_crit95.
    Returns (results, {generator: surrogates})."""
    results, surrogates = {}, {}
    for gen in GENERATORS:
        sur = generate_surrogates(gen, yw, n_surr, seed)
        surrogates[gen] = sur
        for scenario, keep in keeps.items():
            r_obs = float(corr_grid(x[None, None, :], np.where(keep, yw, np.nan))[0][0, 0])
            r_s = corr_grid(x[None, None, :], np.where(keep[None, :], sur, np.nan), chunk)[0][:, 0, 0]
            results[(scenario, gen)] = {"r_obs": r_obs, "r_s": r_s,
                                        "p": float((1 + np.sum(r_s >= r_obs - 1e-12)) / (1 + n_surr)),
                                        "r_crit95": float(np.nanquantile(r_s, 0.95))}
    return results, surrogates


# ---------------------------------------------------------------- slopes of z on SPI (amplitude correspondence)
def _slopes_xy(x, y):
    """(r, s_x, s_y, OLS slope, RMA slope) of y on x (standard deviations with ddof = 1)."""
    sx, sy = float(np.std(x, ddof=1)), float(np.std(y, ddof=1))
    r = float(np.corrcoef(x, y)[0, 1])
    return r, sx, sy, r * sy / sx, np.sign(r) * sy / sx


def slope_amplitude(x, y, dates, nu, date_fmt="%Y-%m"):
    """OLS and RMA (reduced major axis) slopes of y on x with 95% intervals (OLS: b +- t SE_b with the Gao nu; RMA:
    Jolicoeur and Mosimann 1968), leave-one-out slopes and Cook's distance of the OLS fit; the dates are named with
    date_fmt (months, or days with "%Y-%m-%d"). Returns a dict."""
    n = len(x)
    r, sx, sy, b_ols, b_rma = _slopes_xy(x, y)
    xm, ym = float(x.mean()), float(y.mean())
    a_ols, a_rma = ym - b_ols * xm, ym - b_rma * xm
    t_q, t_q_n2 = float(t_dist.ppf(0.975, nu)), float(t_dist.ppf(0.975, n - 2))
    se_b = (sy / sx) * np.sqrt((1 - r ** 2) / nu)
    se_b_n2 = (sy / sx) * np.sqrt((1 - r ** 2) / (n - 2))
    B = t_q ** 2 * (1 - r ** 2) / nu
    ci_rma = (b_rma * (np.sqrt(B + 1) - np.sqrt(B)), b_rma * (np.sqrt(B + 1) + np.sqrt(B)))
    loo = np.array([_slopes_xy(x[np.arange(n) != i], y[np.arange(n) != i])[3:] for i in range(n)])   # leave one out
    e = y - (a_ols + b_ols * x)
    h = 1 / n + (x - xm) ** 2 / np.sum((x - xm) ** 2)
    s2 = np.sum(e ** 2) / (n - 2)
    cook = e ** 2 / (2 * s2) * h / (1 - h) ** 2
    imax = int(np.argmax(np.abs(loo[:, 0] - b_ols)))
    return {"n": n, "r": r, "nu": nu, "sx": sx, "sy": sy, "xm": xm, "ym": ym, "t": t_q,
            "b_ols": b_ols, "a_ols": a_ols, "se_b": float(se_b),
            "ci_ols": (b_ols - t_q * se_b, b_ols + t_q * se_b),
            "ci_ols_n2": (b_ols - t_q_n2 * se_b_n2, b_ols + t_q_n2 * se_b_n2),
            "b_rma": b_rma, "a_rma": a_rma, "ci_rma": ci_rma, "loo": loo, "cook": cook,
            "imax": imax, "month_max": dates[imax].strftime(date_fmt), "date_fmt": date_fmt, "dmax": float(loo[imax, 0] - b_ols),
            "x": x, "y": y, "dates": dates}


def slope_rows(slopes, unit="month"):
    """Rows of the slope table and of the leave-one-out table (slopes: scenario -> slope_amplitude dict); unit ("month" or
    "day") names the columns of the most influential and of the excluded date."""
    rows, rows_loo = [], []
    for scenario, p in slopes.items():
        rows.append({"scenario": scenario, "n": p["n"], "r": p["r"], "gao_nu": p["nu"],
                     "slope_ols": p["b_ols"], "slope_ols_ci_low": p["ci_ols"][0], "slope_ols_ci_high": p["ci_ols"][1],
                     "slope_ols_ci_low_n2": p["ci_ols_n2"][0], "slope_ols_ci_high_n2": p["ci_ols_n2"][1],
                     "intercept_ols": p["a_ols"], "slope_rma": p["b_rma"], "slope_rma_ci_low": p["ci_rma"][0],
                     "slope_rma_ci_high": p["ci_rma"][1], "intercept_rma": p["a_rma"], "s_x": p["sx"], "s_y": p["sy"],
                     "loo_ols_min": p["loo"][:, 0].min(), "loo_ols_max": p["loo"][:, 0].max(),
                     "loo_rma_min": p["loo"][:, 1].min(), "loo_rma_max": p["loo"][:, 1].max(),
                     f"most_influential_{unit}": p["month_max"], "ols_change_most_influential": p["dmax"]})
        for i in range(p["n"]):
            rows_loo.append({"scenario": scenario, f"excluded_{unit}": p["dates"][i].strftime(p["date_fmt"]), "x": p["x"][i],
                             "y": p["y"][i], "slope_ols_loo": p["loo"][i, 0], "slope_rma_loo": p["loo"][i, 1],
                             "cook_d": p["cook"][i]})
    return pd.DataFrame(rows), pd.DataFrame(rows_loo)


# ---------------------------------------------------------------- R^2 of z on SPI-q(t - k) over a grid of windows and lags
def scatter_pairs(spi, zm, qs, ks):
    """Pairs (x = SPI-q(t - k), y = z(t), months) of every cell (q, k) where both exist."""
    cells = {}
    for q in qs:
        for k in ks:
            x = spi[f"SPI_{q}"].shift(k).reindex(zm.index)
            ok = x.notna() & zm.notna()
            cells[(q, k)] = (x[ok].to_numpy(float), zm[ok].to_numpy(float), x.index[ok])
    return cells


def slope_sign(b):
    """"+" for a positive slope, "−" otherwise."""
    return "+" if b > 0 else "−"


def scatter_r2(cells, excluded_months):
    """OLS R^2 (with intercept) and slope of z on SPI-q(t - k) per cell and scenario: {(q, k, scenario): (n, r2, slope)}."""
    out = {}
    for (q, k), (x, y, months) in cells.items():
        for scenario, keep in scenario_masks(months, excluded_months).items():
            xe, ye = x[keep], y[keep]
            b = float(np.sum((xe - xe.mean()) * (ye - ye.mean())) / np.sum((xe - xe.mean()) ** 2))
            a = float(ye.mean() - b * xe.mean())
            ss_res, ss_tot = float(np.sum((ye - (a + b * xe)) ** 2)), float(np.sum((ye - ye.mean()) ** 2))
            out[(q, k, scenario)] = (int(len(xe)), 1.0 - ss_res / ss_tot, b)
    return out


# ---------------------------------------------------------------- result tables
def correlation_rows(cor, qs, ks):
    """Table of the cells of correlations(): scenario (SCENARIOS order of cor), q, k, n, r and Gao delta, nu, M and one-sided p."""
    return pd.DataFrame([{"scenario": scenario, "q": q, "k": k, "n": int(c["n"][iq, ik]), "r": c["r"][iq, ik],
                          "gao_delta": c["delta"][iq, ik], "gao_nu": c["nu"][iq, ik], "gao_M": int(c["M"][iq, ik]),
                          "gao_p_one_sided": c["p_gao"][iq, ik]}
                         for scenario, c in zip(SCENARIOS, cor) for iq, q in enumerate(qs) for ik, k in enumerate(ks)])


def family_rows(cor, fam, qs, ks, n_surr, seed):
    """Table of the family test per scenario and generator: best cell, maximum r, family p, critical r and the Gao-Sidak p of
    the q of the best cell."""
    rows = []
    for scenario, c in zip(SCENARIOS, cor):
        for gen in GENERATORS:
            f = fam[(scenario, gen)]
            sidak = c["sidak"][f["iq"]]
            rows.append({"scenario": scenario, "generator": gen, "best_q": qs[f["iq"]], "best_k": ks[f["ik"]], "r_max": f["r_max"],
                         "family_p_one_sided": f["p_family"], "r_crit95": f["r_crit95"], "gao_sidak_p_best_q": sidak["p_sidak"],
                         "gao_n_i": sidak["n_i"], "n_surrogates": n_surr, "seed": seed})
    return pd.DataFrame(rows)


def cell_rows(cor):
    """Table of the single-cell correlations (cell_correlation) per scenario."""
    return pd.DataFrame([{"scenario": scenario, "n": c["n"], "r": c["r"], "gao_delta": c["delta"], "gao_nu": c["nu"],
                          "gao_M": c["M"], "gao_p_one_sided": c["p_gao"]} for scenario, c in zip(SCENARIOS, cor)])


def cell_surrogate_rows(fam, n_surr, seed):
    """Table of the single-cell surrogate test (cell_surrogate_test) per scenario and generator."""
    return pd.DataFrame([{"scenario": scenario, "generator": gen, "r_obs": fam[(scenario, gen)]["r_obs"],
                          "p_one_sided": fam[(scenario, gen)]["p"], "r_crit95": fam[(scenario, gen)]["r_crit95"],
                          "n_surrogates": n_surr, "seed": seed} for scenario in SCENARIOS for gen in GENERATORS])


def scatter_r2_rows(r2, qs, ks):
    """Table of scatter_r2(): q, k, scenario, n, r2, OLS slope and its sign."""
    return pd.DataFrame([{"q": q, "k": k, "scenario": scenario, "n": r2[(q, k, scenario)][0], "r2": r2[(q, k, scenario)][1],
                          "ols_slope": r2[(q, k, scenario)][2], "sign": slope_sign(r2[(q, k, scenario)][2])}
                         for q in qs for k in ks for scenario in SCENARIOS])


def daily_lag0_rows(res):
    """Table of daily_lag0_correlations (one row per scenario)."""
    return pd.DataFrame([{"scenario": c["scenario"], "n": c["n"], "spearman_rho": c["spearman"], "pearson_r": c["pearson"],
                          "gao_delta": c["delta"], "gao_nu": c["nu"], "gao_M": c["M"], "p_gao_spearman": c["p_gao_spearman"],
                          "p_gao_pearson": c["p_gao_pearson"]} for c in res])
