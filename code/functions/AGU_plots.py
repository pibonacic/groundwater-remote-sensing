"""AGU poster figures.

Figure 1 (50 x 14.89 cm): Taylor diagram of both sites and the observed and EN-RF depth series.
Figure 2 (36 x 19 cm): annual cycle and year by day-of-year heatmap of the North site.
Figure 3 (width of figure 1, 3 cm taller): rain against the level of the North site; top, the observed period (monthly and
daily standardized level against SPI, series and scatter with OLS fit); bottom, the modeled period (depth and accumulated
rain).

Run from code/:  python -m functions.AGU_plots
"""
from pathlib import Path

import matplotlib
import matplotlib.dates as mdates
import numpy as np
import pandas as pd
import seaborn as sns
from fontTools.ttLib import TTFont
from fontTools.varLib import instancer
from matplotlib import font_manager
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.colors import ListedColormap
from matplotlib import patheffects
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
from matplotlib.textpath import TextPath
from matplotlib.ticker import MaxNLocator, MultipleLocator
from PIL import Image

import config as cfg
from functions.plots import _calendar_date, _month_axis

OUT_DIR = cfg.OUTPUTS_DIR / "AGU"
VARIABLE_FONT = Path.home() / "Library" / "Fonts" / "Montserrat-VariableFont_wght.ttf"
FS = 16                                         # every text, in points at the final printed size

# Style shared by the three figures; widths and marker sizes in points.
INK = "#1a1a1a"                                 # 90 % black: text, spines, ticks, observed data of figures 1 and 2
ANOMALY = "#4d4d4d"                             # observed GW anomalies of figure 3: softer than INK
GRID_COLOR, GRID_ALPHA, GRID_LW = "#b0b0b0", 0.4, 0.6
GRID_FLAT = "#dfdfdf"                           # the grid over white, opaque: for the arcs and rays of the Taylor diagram
AXIS_LW = 0.8                                   # spines and ticks
LW_SERIES, LW_MINOR, LW_FIT = 1.1, 0.8, 1.5     # series; dense or background series; fitted line
LW_REF, REF_COLOR = 0.9, "0.4"                  # reference lines
STYLE = {"figure.facecolor": "white", "axes.facecolor": "white", "savefig.facecolor": "white",
         "savefig.edgecolor": "white", "savefig.transparent": False,
         "text.color": INK, "axes.labelcolor": INK, "axes.edgecolor": INK, "xtick.color": INK, "ytick.color": INK,
         "axes.linewidth": AXIS_LW, "xtick.major.width": AXIS_LW, "ytick.major.width": AXIS_LW,
         "xtick.minor.width": AXIS_LW, "ytick.minor.width": AXIS_LW,
         "grid.color": GRID_COLOR, "grid.alpha": GRID_ALPHA, "grid.linewidth": GRID_LW,
         "legend.frameon": False, "legend.borderpad": 0, "legend.borderaxespad": 0.25, "legend.handletextpad": 0.4}

_BLIND = sns.color_palette("colorblind")
SITE_COLORS = {"North": _BLIND[0], "South": _BLIND[3]}      # blue and vermillion

SITES = {"sdh1": ("North", "05_models_4_vars_hy_staged"),               # site: label, development folder
         "sdh2": ("South", "05_models_4_vars_hy_joint_staged")}
MODELS = {"climatology": ("Baseline", "o"), "elastic_net": ("Elastic Net", "s"),            # model: label, marker
          "random_forest": ("Random Forest", "^"), "hybrid_staged": ("EN-RF", "P")}
PERIODS = ("Development", "Holdout")
SERIES_MODEL = "hybrid_staged"
BOUNDARY = pd.Timestamp("2025-11-03")   # first holdout day

# Layout of figure 1 in cm. The top of the Taylor square is the top of the North panel; below the square goes its
# legend, in the same column, whose bottom is level with the bottom of the date labels of the series panels.
# The left column (Taylor diagram) is a third of the width and the right column (series panels) two thirds.
W1, H1 = 50, 50 * 15 / 54 + 1
SPLIT = W1 / 3                                  # boundary of the two columns
TOP, BOTTOM = H1 - 1.05, 1.65                   # of the series panels and the Taylor column
TAYLOR_LEFT, TAYLOR_BOTTOM, LEGEND_BOTTOM = 2.83, 2.1, 0.25   # Taylor content centered in the left column
TAYLOR_YLABEL = 1.55                            # cm from TAYLOR_LEFT to the center of the y label of the Taylor diagram
TAYLOR = TOP - TAYLOR_BOTTOM                    # side of the Taylor square
SERIES_LEFT, SERIES_RIGHT, SERIES_GAP = 18.8, W1 - 0.8, 0.3    # SERIES_LEFT: the "GW depth" label starts at SPLIT
ROW = 0.85                                      # height of a legend or label row inside a panel
MARGINS = ((ROW, 0.2), (ROW, ROW))              # cm free of data at the (top, bottom) of the North and South panels
DEPTH_TICK = 20                                 # cm of depth between the y ticks of the series panels
MODEL_DASHES = (0, (2, 1))                      # of the modeled series, in line widths
# Normalized centered RMSE of the arcs of the Taylor diagram, each with the angle (degrees, seen from the observed
# point) of its label, clear of the points.
CRMSE_LABELS = {0.25: 120, 0.5: 150, 0.75: 153, 1.0: 156, 1.25: 115}
CRMSE_TITLE_ANGLE = 129                         # where the name of the arcs runs, just outside the outermost one

# Layout of figure 2 in cm. Both panels have the same left and right edges; the colorbar is outside them.
W2, H2 = 36, 19
LEFT2, WIDTH2 = 2.8, 30.2
HEAT_BOTTOM, HEAT_HEIGHT, CYCLE_BOTTOM, CYCLE_HEIGHT = 0.95, 9.5, 10.75, 8.05
CYCLE_HEADROOM = 1.35                           # for the legend inside the top panel
CYCLE_DEEPER = 4                                # cm of GW depth added below the deepest value of the top panel
HALO_OBSERVED = 1.2                             # white halo of the name of the observed days in the heatmap
LABELED_YEAR = 2025                             # heatmap row whose dashed box is named
# Pastel colormap, shallow to deep: control points in CIELAB (L*, a*, b*) with equal steps of L* and nearly equal
# distances, from a pale cream through aqua to a soft version of the North blue.
LAB_POINTS = np.array([[96, -3, 18], [77, -17, -11], [58, -1, -38]], float)
RGB_TO_XYZ = np.array([[0.4124564, 0.3575761, 0.1804375], [0.2126729, 0.7151522, 0.0721750],
                       [0.0193339, 0.1191920, 0.9503041]])
D65 = np.array([0.95047, 1.0, 1.08883])

# Layout of figure 3 in cm (width of figure 1): two halves of the same height, each with its axis labels. The top half
# holds two blocks of the same geometry, a wide series panel and a square scatter, with equal gaps between the four axes;
# the bottom panel goes from the left edge of the first series to the right edge of the second scatter.
H3 = H1 + 3
HALF = H3 / 2
LEFT3, RIGHT3 = 1.75, 2.05                      # of the figure: room for the y labels and for the rain axis below
TOP_GAP = 1.65                                  # between the top axes: y labels of the first scatter
TOP3_BOTTOM, TOP3_TOP, LOW3_BOTTOM, LOW3_TOP = HALF + 1.65, H3 - 0.25, 0.95, HALF - 0.2
SIDE = TOP3_TOP - TOP3_BOTTOM                   # side of the scatter, height of the series
SERIES3 = (W1 - LEFT3 - RIGHT3 - 3 * TOP_GAP) / 2 - SIDE                   # width of the series
WINDOW = (pd.Timestamp("2024-07-01"), pd.Timestamp("2026-11-30"))       # of the top half: drawn and computed
LOW_WINDOW_START = pd.Timestamp("2012-01-01")
FOCUS_MONTHS = (1, 2, 3)                        # months omitted from the monthly case, the only ones of the daily case
RAIN_LAG, SPI_Q = 6, 3                          # months
MS, MS_SERIES, MS_DAILY_SCATTER = 5.5, 4.2, 2.8     # markers: monthly scatter; monthly series; daily scatter
SERIES_BELOW = 0.25                             # cm, at least, free of data at the bottom of the top series
SCATTER_PAD = 0.25                              # cm, at least, between the scatter points and the sides of the square
AMBER, PURPLE, FIT_COLOR = "#E69F00", _BLIND[4], _BLIND[3]  # 3-month rain (and SPI-3m), 15-day rain (and SPI-15d), fit
CASES = {"monthly": {"spi": f"SPI-{SPI_Q}m (t − {RAIN_LAG})", "color": AMBER, "months": "Apr–Dec",
                     "used": "without Jan–Mar"},
         "daily": {"spi": "SPI-15d", "color": PURPLE, "months": "Jan–Mar", "used": "Jan–Mar only"}}


def setup_fonts():
    """Montserrat Regular as a static instance of the installed variable font (matplotlib cannot choose the weight of a
    variable font), registered and set as the font of text and mathtext. Also sets the shared STYLE."""
    path = OUT_DIR / "fonts" / "Montserrat-Regular.ttf"
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        instancer.instantiateVariableFont(TTFont(VARIABLE_FONT), {"wght": 400}, updateFontNames=True).save(path)
    font_manager.fontManager.addfont(str(path))
    matplotlib.rcParams.update({"font.family": "Montserrat", "font.size": FS, "axes.labelsize": FS,
                                "xtick.labelsize": FS, "ytick.labelsize": FS, "legend.fontsize": FS,
                                "pdf.fonttype": 42, "mathtext.fontset": "custom", "mathtext.rm": "Montserrat",
                                "mathtext.it": "Montserrat",
                                "mathtext.fallback": "stixsans"})      # Montserrat has no Greek letters
    matplotlib.rcParams.update(STYLE)


def _axes(fig, left, bottom, width, height, **kwargs):
    """An axes placed in cm from the lower left corner of the figure."""
    w, h = fig.get_size_inches() * 2.54
    return fig.add_axes([left / w, bottom / h, width / w, height / h], **kwargs)


def _month_year(x, i):
    """Month name, with the year under the first tick and each January."""
    d = mdates.num2date(x)
    return f"{d:%b}" + (f"\n{d.year}" if i == 0 or d.month == 1 else "")


# ---------------------------------------------------------------- FIGURE 1
def _marker(marker, color, period, size=10):
    """Development is hollow, holdout is filled."""
    filled = period == "Holdout"
    return {"marker": marker, "ms": size, "ls": "", "mfc": color if filled else "none",
            "mec": "white" if filled else color, "mew": 0.4 if filled else 1.2}


def taylor_point(r, alpha):
    """Cartesian position in a Taylor diagram: radius alpha, angle arccos(r)."""
    return alpha * r, alpha * np.sqrt(1 - r ** 2)


def taylor_panel(ax, metrics):
    """Taylor diagram of both sites on cartesian axes: radius alpha, angle arccos(r). The arcs around the observed point
    (1, 0) are the centered RMSE over the standard deviation of the observations (normalized: each site and period has
    its own).

    metrics has one row per point with the columns site, period, model, r and alpha."""
    assert (metrics["r"] >= 0).all(), "negative correlation: the diagram only draws the first quadrant"
    rmax = max(1.3, 1.1 * metrics["alpha"].max())
    cm = TAYLOR / rmax                                  # cm per unit of alpha
    theta = np.linspace(0, np.pi / 2, 300)
    arc = lambda radius, **kw: ax.plot(radius * np.cos(theta), radius * np.sin(theta), **kw)
    ticks = np.arange(0, rmax, 0.2)
    for v in ticks[1:]:
        arc(v, c=GRID_FLAT, lw=GRID_LW, zorder=0)
    arc(rmax, c=INK, lw=AXIS_LW, clip_on=False)
    arc(1, c=INK, ls="--", lw=LW_REF)
    for r in (0, 0.2, 0.4, 0.6, 0.8, 0.9, 0.95, 0.99, 1.0):
        c, s = taylor_point(r, 1)
        ax.plot([0, rmax * c], [0, rmax * s], c=GRID_FLAT, lw=GRID_LW, zorder=0)
        ax.plot([(rmax - 0.035) * c, rmax * c], [(rmax - 0.035) * s, rmax * s], c=INK, lw=AXIS_LW)
        out = rmax + 0.15 / cm      # anchored by the side facing the arc, so no label crosses it
        ax.text(out * c, out * s, f"{r:g}" if r < 1 else "1.0", ha="left" if r else "center",
                va="bottom" if r < 0.7 else "center")
    out = rmax + 1.7 / cm
    ax.text(*taylor_point(np.cos(np.pi / 4), out), "Correlation", ha="center", va="center", rotation=-45,
            rotation_mode="anchor")

    halo = {"fc": "white", "ec": "none", "pad": 0.5}
    outline = [patheffects.withStroke(linewidth=3, foreground="white")]     # a halo that hides less than a box
    from_observed = lambda radius, angle: (1 + radius * np.cos(angle), radius * np.sin(angle))
    phi = np.linspace(0, np.pi, 600)
    for d, angle in CRMSE_LABELS.items():
        x, y = from_observed(d, phi)
        keep = (x >= 0) & (np.hypot(x, y) <= rmax)
        ax.plot(x[keep], y[keep], c="0.55", ls=":", lw=LW_REF, zorder=1, label=f"cRMSE {d:g}")
        ax.text(*from_observed(d, np.radians(angle)), f"{d:g}", color="0.4", ha="center", va="center", bbox=halo,
                zorder=2)
    ax.text(*from_observed(max(CRMSE_LABELS) + 0.42 / cm, np.radians(CRMSE_TITLE_ANGLE)),
            r"cRMSE$\,/\,\sigma_{\mathrm{obs}}$", ha="center", va="center", rotation=CRMSE_TITLE_ANGLE - 90,
            rotation_mode="anchor", path_effects=outline, zorder=2)

    ax.plot(1, 0, "x", c=INK, ms=11, mew=1.5, clip_on=False, zorder=4)      # the observations
    ax.text(1 - 0.12 / cm, 0.25 / cm, "Observed", ha="center", va="bottom", path_effects=outline, zorder=2)
    for _, row in metrics.iterrows():
        ax.plot(*taylor_point(row["r"], row["alpha"]), zorder=3, label=f"{row['site']} {row['model']} {row['period']}",
                **_marker(MODELS[row["model"]][1], SITE_COLORS[row["site"]], row["period"]))
    ax.set_xlim(0, rmax)
    ax.set_ylim(0, rmax)
    ax.set_aspect("equal")
    ax.set_xticks(ticks)
    ax.tick_params(axis="x", labelbottom=False)             # the y axis gives the scale of alpha
    ax.set_yticks(ticks, [f"{v:.1f}" for v in ticks])
    ax.spines[["top", "right"]].set_visible(False)


def series_panel(ax, preds, site):
    """Observed depth and EN-RF prediction of one site, with its name; preds maps each period to its table of
    predictions.

    Each period is drawn on a daily index, so missing days stay as gaps and the two periods are not joined."""
    for table in preds.values():
        daily = table.asfreq("D")
        ax.plot(daily["observed"], c=INK, lw=LW_SERIES)
        ax.plot(daily[SERIES_MODEL], c=SITE_COLORS[site], lw=LW_SERIES, ls=MODEL_DASHES)
    ax.axvline(BOUNDARY, c=REF_COLOR, lw=LW_REF)
    ax.yaxis.set_major_locator(MultipleLocator(DEPTH_TICK))
    ax.annotate(site, (0, 1), xycoords="axes fraction", xytext=(8, -7), textcoords="offset points",
                color=SITE_COLORS[site], va="top")
    ax.grid()


def _legend(fig, x, y, handles, loc, ncols, **kwargs):
    """A frameless legend anchored at (x, y) cm."""
    w, h = fig.get_size_inches() * 2.54
    fig.legend(handles=handles, loc=loc, bbox_to_anchor=(x / w, y / h), ncols=ncols, borderaxespad=0, **kwargs)


def taylor_legend(fig):
    """Below the Taylor diagram, in two rows: models (marker shape) and periods (hollow or filled). The sites (colors)
    are named in the series panels."""
    handles = [Line2D([], [], label=label, **_marker(marker, "0.3", "Holdout")) for label, marker in MODELS.values()]
    handles += [Line2D([], [], label=period, **_marker("o", "0.3", period)) for period in PERIODS]
    _legend(fig, TAYLOR_LEFT + TAYLOR / 2, LEGEND_BOTTOM, handles, "lower center", 3, handlelength=0.8,  # filled by
            columnspacing=1.2, labelspacing=0.5)                                                         # columns


def agu_figure(metrics, preds):
    """Taylor diagram with its legend (left) and one series panel per site (right, in the order of SITES); the series
    panels have the same height, each with its own depth scale.

    metrics: see taylor_panel; preds[site][period] is a table indexed by date with observed and EN-RF columns."""
    fig = Figure(figsize=(W1 / 2.54, H1 / 2.54))
    taylor_panel(_axes(fig, TAYLOR_LEFT, TAYLOR_BOTTOM, TAYLOR, TAYLOR), metrics)
    taylor_legend(fig)
    fig.text((TAYLOR_LEFT - TAYLOR_YLABEL) / W1, (TAYLOR_BOTTOM + TOP) / 2 / H1,
             r"$\sigma_{\mathrm{pred}}\,/\,\sigma_{\mathrm{obs}}$",
             rotation=90, ha="center", va="center")

    height = (TOP - BOTTOM - SERIES_GAP) / 2
    width = SERIES_RIGHT - SERIES_LEFT
    bottom_ax = _axes(fig, SERIES_LEFT, BOTTOM, width, height)
    top_ax = _axes(fig, SERIES_LEFT, TOP - height, width, height, sharex=bottom_ax)
    for ax, (site, (label, _)), (above, below) in zip((top_ax, bottom_ax), SITES.items(), MARGINS):
        series_panel(ax, preds[site], label)
        values = pd.concat(preds[site].values())[["observed", SERIES_MODEL]].to_numpy()
        per_cm = (np.nanmax(values) - np.nanmin(values)) / (height - above - below)     # cm of depth per cm of paper
        ax.set_ylim(np.nanmax(values) + below * per_cm, np.nanmin(values) - above * per_cm)     # inverted: deeper is down
    dates = pd.DatetimeIndex(np.concatenate([t.index for p in preds.values() for t in p.values()]))
    bottom_ax.set_xlim(dates.min(), dates.max())
    bottom_ax.xaxis.set_major_locator(mdates.MonthLocator(bymonth=(1, 3, 5, 7, 9, 11)))
    bottom_ax.xaxis.set_major_formatter(_month_year)
    top_ax.tick_params(axis="x", labelbottom=False)
    fig.text(SPLIT / W1, (BOTTOM + TOP) / 2 / H1, "GW depth (cm)", rotation=90, ha="left", va="center")   # left edge

    # Period names centered over their period (North panel) and the line legend (lower left of the South panel).
    for period, start, end in zip(PERIODS, (dates.min(), BOUNDARY), (BOUNDARY, dates.max())):
        top_ax.annotate(period, (start + (end - start) / 2, 1), xycoords=("data", "axes fraction"), xytext=(0, -7),
                        textcoords="offset points", ha="center", va="top")
    _legend(fig, SERIES_LEFT + 0.3, BOTTOM + 0.2,
            [Line2D([], [], c=INK, lw=LW_SERIES, label="Observed"),
             Line2D([], [], c="0.45", lw=LW_SERIES, ls=MODEL_DASHES, label="EN-RF Prediction")], "lower left", 2, handlelength=1.8,
            columnspacing=1.4)
    return fig


def load_data():
    """Predictions and pooled metrics (stratum all) of both sites, development (out-of-fold) and holdout."""
    metrics, preds = [], {}
    for site, (label, dev_dir) in SITES.items():
        base = cfg.OUTPUTS_DIR / site / "raw_target_raw_inputs" / "hold_1y"
        files = {"Development": (base / dev_dir / "oof_predictions.csv", base / dev_dir / "oof_predictions_metrics.csv"),
                 "Holdout": (base / "07_holdout" / "predictions.csv", base / "07_holdout" / "holdout_metrics_by_season.csv")}
        preds[site] = {}
        for period, (pred_path, metric_path) in files.items():
            preds[site][period] = pd.read_csv(pred_path, index_col=0, parse_dates=True)
            table = pd.read_csv(metric_path)
            table = table[(table["stratum"] == "all") & table["model"].isin(list(MODELS))]
            metrics.append(table.assign(site=label, period=period))
    return pd.concat(metrics, ignore_index=True), preds


# ---------------------------------------------------------------- FIGURE 2
def _lab_to_rgb(lab):
    fy = (lab[:, 0] + 16) / 116
    f = np.column_stack([fy + lab[:, 1] / 500, fy, fy - lab[:, 2] / 200])
    xyz = np.where(f > 6 / 29, f ** 3, 3 * (6 / 29) ** 2 * (f - 4 / 29)) * D65
    rgb = xyz @ np.linalg.inv(RGB_TO_XYZ).T
    return np.where(rgb <= 0.0031308, 12.92 * rgb, 1.055 * np.abs(rgb) ** (1 / 2.4) - 0.055)


def rgb_to_lab(rgb):
    linear = np.where(rgb <= 0.04045, rgb / 12.92, ((rgb + 0.055) / 1.055) ** 2.4)
    t = linear @ RGB_TO_XYZ.T / D65
    f = np.where(t > (6 / 29) ** 3, np.cbrt(t), t / (3 * (6 / 29) ** 2) + 4 / 29)
    return np.column_stack([116 * f[:, 1] - 16, 500 * (f[:, 0] - f[:, 1]), 200 * (f[:, 1] - f[:, 2])])


def pastel_cmap(n=256):
    """LAB_POINTS interpolated linearly in CIELAB: L* falls linearly and the color difference between steps is
    (nearly) constant."""
    position = np.linspace(0, 1, len(LAB_POINTS))
    lab = np.column_stack([np.interp(np.linspace(0, 1, n), position, LAB_POINTS[:, k]) for k in range(3)])
    rgb = _lab_to_rgb(lab)
    assert rgb.min() >= 0 and rgb.max() <= 1, "colormap out of the sRGB gamut"
    return ListedColormap(rgb, name="pastel_north")


def combine_series(pred, observed):
    """Predictions before the first observed day and observations from that day on (no prediction after it)."""
    return pd.concat([pred[pred.index < observed.index.min()], observed])


def _depth_limits(ax, values, height, headroom, deeper=0):
    """Inverted depth axis (deeper is down) with headroom cm of the height cm of the panel free of data at the top;
    no ticks in the headroom. The axis reaches deeper cm of GW depth below the deepest value."""
    lo, hi = np.nanmin(values), np.nanmax(values) + deeper
    pad = 0.2
    scale = (hi - lo) / (height - headroom - pad)           # cm of depth per cm of paper
    ax.set_ylim(hi + pad * scale, lo - headroom * scale)
    ax.set_yticks([t for t in MaxNLocator(6).tick_values(lo, hi) if lo - pad * scale <= t <= hi + pad * scale])


def annual_cycle_panel(ax, pred, observed):
    """The predicted depth of every year before the observed period as thin light lines and the observed depth of each
    year as a darker line with its own line style (deeper down), with the legend inside the panel."""
    pred = pred[pred.index < observed.index.min()]
    north = SITE_COLORS["North"]
    light = sns.blend_palette(["white", north], 5)[2]
    years = sorted(set(pred.index.year))
    for year in years:
        p = pred[pred.index.year == year]
        ax.plot(_calendar_date(p.index), p.to_numpy(), c=light, lw=LW_MINOR, alpha=0.45)
    handles = [Line2D([], [], c=light, lw=LW_SERIES, label=f"Modeled {years[0]}–{years[-1]}")]
    obs_years = sorted(set(observed.index.year))
    for year, color, style in zip(obs_years, sns.blend_palette([north, INK], 4), ("-", (0, (4, 1.5)), (0, (1, 1)))):
        o = observed[observed.index.year == year]
        ax.plot(_calendar_date(o.index), o.to_numpy(), c=color, lw=LW_SERIES, ls=style)
        handles.append(Line2D([], [], c=color, lw=LW_SERIES, ls=style, label=f"Observed {year}"))
    _depth_limits(ax, np.r_[pred, observed], CYCLE_HEIGHT, CYCLE_HEADROOM, CYCLE_DEEPER)
    ax.set_ylabel("GW depth (cm)")
    ax.grid()
    ax.legend(handles=handles, loc="upper center", ncols=len(handles), borderaxespad=0.6, handlelength=2.2,
              columnspacing=2.2)


def heatmap_panel(ax, values, observed_days, cmap):
    """One row per year and one column per day of the year (leap-year calendar), as year_doy_heatmap of
    functions/plots.py; dashed rectangles mark the observed days, named inside the one of LABELED_YEAR. Returns the
    mesh."""
    years = np.arange(values.index.year.min(), values.index.year.max() + 1)
    grid = pd.DataFrame(np.nan, index=years, columns=pd.date_range("2000-01-01", "2000-12-31"))
    for year, day, value in zip(values.index.year, _calendar_date(values.index), values.to_numpy()):
        grid.loc[year, day] = value
    no_leap = ~pd.DatetimeIndex([f"{y}-01-01" for y in years]).is_leap_year
    grid.loc[no_leap, pd.Timestamp("2000-02-29")] = grid.loc[no_leap, pd.Timestamp("2000-02-28")]   # display only
    x_edges = np.append(grid.columns, grid.columns[-1] + pd.Timedelta(days=1))
    y_edges = np.append(years, years[-1] + 1) - 0.5
    mesh = ax.pcolormesh(x_edges, y_edges, np.ma.masked_invalid(grid.to_numpy()), cmap=cmap, shading="flat",
                         rasterized=True)
    for year in sorted(set(observed_days.year)):
        days = observed_days[observed_days.year == year]
        run = (days.to_series().diff() != pd.Timedelta(days=1)).cumsum()
        for _, d in days.to_series().groupby(run.to_numpy()):
            start, end = _calendar_date(d.index[[0, -1]])
            ax.add_patch(Rectangle((start, year - 0.44), end + pd.Timedelta(days=1) - start, 0.88, fill=False, ls="--",
                                   lw=LW_REF, ec=INK, clip_on=False, zorder=3))     # inset: adjacent rows stay dashed
    start, end = _calendar_date(observed_days[observed_days.year == LABELED_YEAR][[0, -1]])
    name = "Observed values"
    ink = TextPath((0, 0), name, size=FS, prop=font_manager.FontProperties(family="Montserrat")).get_extents()
    ax.annotate(name, (start + (end + pd.Timedelta(days=1) - start) / 2, LABELED_YEAR),      # the glyphs, not the line
                xytext=(0, -(ink.y0 + ink.y1) / 2), textcoords="offset points", ha="center",   # box, centered in the row
                va="baseline", zorder=2.5,      # white halo over the colors, under the outline
                path_effects=[patheffects.withStroke(linewidth=HALO_OBSERVED, foreground="white")])
    ax.set_yticks(years, [year if year % 2 == 0 else "" for year in years])
    ax.invert_yaxis()
    return mesh


def agu_figure2(pred, observed):
    """Annual cycle (top) and heatmap (bottom) of one site on a shared day-of-year axis. pred and observed are daily
    series indexed by date; from the first observed day on only the observations are shown."""
    fig = Figure(figsize=(W2 / 2.54, H2 / 2.54))
    heat = _axes(fig, LEFT2, HEAT_BOTTOM, WIDTH2, HEAT_HEIGHT)
    cycle = _axes(fig, LEFT2, CYCLE_BOTTOM, WIDTH2, CYCLE_HEIGHT, sharex=heat)
    annual_cycle_panel(cycle, pred, observed)
    mesh = heatmap_panel(heat, combine_series(pred, observed), observed.index, pastel_cmap())
    _month_axis(heat)
    heat.set_xlim(pd.Timestamp("2000-01-01"), pd.Timestamp("2001-01-01"))
    cycle.tick_params(axis="x", labelbottom=False)
    bar = fig.colorbar(mesh, cax=_axes(fig, LEFT2 + WIDTH2 + 0.35, HEAT_BOTTOM, 0.6, HEAT_HEIGHT))
    bar.set_label("GW depth (cm)")
    bar.ax.invert_yaxis()   # shallow on top, as the depth axes
    return fig


# ---------------------------------------------------------------- FIGURE 3
def standardized_pairs(base):
    """Observed standardized level z and SPI of the whole observed record: monthly with SPI-3 lagged RAIN_LAG months
    (month-end index) and daily with SPI-15d at lag 0. used marks the rows of the case that enters its statistics."""
    tables = base / "10_validation_rain" / "tables"
    read = lambda path: pd.read_csv(tables / path, index_col=0, parse_dates=True)
    spi = read("spi_monthly.csv")[f"SPI_{SPI_Q}"]
    assert spi.index.equals(pd.date_range(spi.index[0], spi.index[-1], freq="ME")), "monthly SPI is not contiguous"
    monthly = pd.concat([spi.shift(RAIN_LAG).rename("spi"), read("observed/z_monthly.csv")["z_monthly"].rename("z")],
                        axis=1).dropna()
    daily = pd.concat([read("spi_15d_daily.csv")["SPI_15d"].rename("spi"),
                       read("observed/harmonic_anomalies.csv")["z"]], axis=1).asfreq("D")
    daily = daily[daily["z"].first_valid_index():]
    monthly["used"] = ~monthly.index.month.isin(FOCUS_MONTHS)
    daily["used"] = daily.index.month.isin(FOCUS_MONTHS)
    return {"monthly": monthly, "daily": daily}


def pair_statistics(table):
    """Spearman and Pearson r of all pairs and of the used ones, and of z on SPI of the used ones the slope and
    intercept of the ordinary least squares (OLS) fit and R²."""
    pairs = table.dropna()
    used = pairs[pairs["used"]]
    slope = used["spi"].cov(used["z"]) / used["spi"].var()
    intercept = used["z"].mean() - slope * used["spi"].mean()
    return {"n_all": len(pairs), "n_used": len(used), "rs_all": pairs["spi"].corr(pairs["z"], method="spearman"),
            "rs_used": used["spi"].corr(used["z"], method="spearman"), "r_all": pairs["spi"].corr(pairs["z"]),
            "r_used": used["spi"].corr(used["z"]), "slope": slope, "intercept": intercept,
            "r2": used["spi"].corr(used["z"]) ** 2}


def modeled_rain_level(base):
    """Modeled depth (cm) before the first observed day, and the rain accumulated over trailing windows: 90 days lagged
    RAIN_LAG months (value at t = rain at t − RAIN_LAG months, as rain_level_figure of functions/plots.py) and 15 days
    without lag."""
    table = pd.read_csv(base / "08_predictions" / "predictions.csv", index_col=0, parse_dates=True)
    end = table["observed"].dropna().index.min() - pd.Timedelta(days=1)
    rain = pd.read_csv(base / "10_validation_rain" / "tables" / "precip_accumulated.csv", index_col=0, parse_dates=True)
    late = rain["precip_mm"].rolling(90, min_periods=90).sum()
    late.index = late.index + pd.DateOffset(months=RAIN_LAG)
    late = late[~late.index.duplicated(keep="first")]       # 28–31 Aug -> 28 Feb: the 28 Aug is kept
    clip = lambda s: s[LOW_WINDOW_START:end]
    return clip(table["pred"]).asfreq("D"), clip(late), clip(rain["precip_15d_mm"])


def observed_series_panel(ax, table, case, stats):
    """z (GW anomalies) and SPI of the window, with the legend in one row at the top and the Spearman ρ of all pairs and
    of the used ones in the lower right corner; the y axis is named in the monthly case only. Monthly values are drawn at mid-month and joined, with markers (of z
    filled when used and hollow when omitted); of the daily ones a grey line joins all the days and a dark one the used
    days of each year."""
    style = CASES[case]
    label = f"GW anomalies ({style['months']})"
    if case == "monthly":
        x = table.index.to_period("M").to_timestamp() + pd.Timedelta(days=14)
        line = {"c": ANOMALY, "lw": LW_SERIES}
        used = {"marker": "o", "ms": MS_SERIES, "ls": "", "mfc": ANOMALY, "mec": ANOMALY, "mew": LW_MINOR}
        rain = {**used, "c": style["color"], "mfc": style["color"], "mec": style["color"], "ls": "-", "lw": LW_SERIES}
        ax.plot(x, table["spi"], **rain)
        ax.plot(x, table["z"], **line)
        ax.plot(x[~table["used"]], table["z"][~table["used"]], zorder=3, **{**used, "mfc": "white"})
        ax.plot(x[table["used"]], table["z"][table["used"]], zorder=3, **used)
        handle = Line2D([], [], label=label, **{**used, **line, "ls": "-"})
        spi_handle = Line2D([], [], label=style["spi"], **rain)
    else:
        x = table.index
        ax.plot(x, table["spi"], c=style["color"], lw=LW_MINOR)
        ax.plot(x, table["z"], c="0.62", lw=LW_MINOR)
        ax.plot(x, table["z"].where(table["used"]), c=ANOMALY, lw=LW_SERIES, zorder=3)     # gaps between the years
        handle = Line2D([], [], c=ANOMALY, lw=LW_SERIES, label=label)
        spi_handle = Line2D([], [], c=style["color"], lw=LW_MINOR, label=style["spi"])
    ax.set_xlim(*WINDOW)
    ax.xaxis.set_major_locator(mdates.MonthLocator(bymonth=(1, 7)))        # labeled and with a grid line
    ax.xaxis.set_minor_locator(mdates.MonthLocator(bymonth=(4, 10)))       # ticks only
    ax.xaxis.set_major_formatter(_month_year)
    if case == "monthly":
        ax.set_ylabel("Standardized value", labelpad=3)
    ax.grid()
    ax.legend(handles=[handle, spi_handle], loc="upper center", ncols=2, handlelength=1.2, handletextpad=0.3,
              columnspacing=0.9)
    rho = r"$\mathrm{\rho}$"                               # upright, from the fallback font of mathtext
    ax.annotate(f"All: {rho} = {stats['rs_all']:.2f}    {style['months']}: {rho} = {stats['rs_used']:.2f}", (1, 0),
                xycoords="axes fraction", xytext=(-5, 5), textcoords="offset points", ha="right", va="bottom")


def covered_points(ax, artists, points, radius):
    """Number of points (data coordinates) closer than radius points to the box of any of the artists, in a figure
    already drawn on an Agg canvas."""
    renderer = ax.figure.canvas.get_renderer()
    xy = ax.transData.transform(points)
    r = radius * ax.figure.dpi / 72
    hit = np.zeros(len(xy), bool)
    for artist in artists:
        box = artist.get_window_extent(renderer)
        hit |= ((xy > (box.x0 - r, box.y0 - r)) & (xy < (box.x1 + r, box.y1 + r))).all(axis=1)
    return int(hit.sum())


def drawn_points(ax):
    """Points of every line of the axes, also along the segments; NaN keeps the gaps."""
    drawn = []
    for line in ax.lines:
        xy = np.column_stack([ax.convert_xunits(line.get_xdata()), line.get_ydata()]).astype(float)
        t, i = np.linspace(0, len(xy) - 1, 20 * len(xy)), np.arange(len(xy))
        drawn.append(np.column_stack([np.interp(t, i, xy[:, 0]), np.interp(t, i, xy[:, 1])]))
    return np.vstack(drawn)


def fit_series_limits(ax):
    """Limits of a top series that leave every line and marker clear of the legend (top) and of the r text (lower right
    corner): the cm free of data at the top and at the bottom (SERIES_BELOW at least) grow until nothing is covered."""
    legend = ax.get_legend()
    drawn = drawn_points(ax)
    low, high = np.nanmin(drawn[:, 1]), np.nanmax(drawn[:, 1])
    texts = ((*legend.get_texts(), *legend.legend_handles), tuple(ax.texts))        # top, bottom
    free = [0.0, SERIES_BELOW]
    FigureCanvasAgg(ax.figure).draw()
    while sum(free) < SIDE / 2:
        per_cm = (high - low) / (SIDE - sum(free))
        ax.set_ylim(low - free[1] * per_cm, high + free[0] * per_cm)
        hit = [covered_points(ax, artists, drawn, MS_SERIES / 2 + 1) for artists in texts]
        if not any(hit):
            break
        free = [cm + 0.02 * bool(n) for cm, n in zip(free, hit)]
    else:
        raise RuntimeError("series: no limits keep the data clear of the texts")
    ax.set_yticks(np.arange(np.ceil(low), np.floor(high) + 1))          # no ticks above or below the data


def scatter_panel(ax, table, case, stats):
    """z (GW anomalies) against SPI of the used pairs, with the OLS and 1:1 lines, their legend (upper left) and R²
    (lower right). Both axes have the same limits and ticks, centered on the range of all the
    values: the narrowest square that leaves the points and both lines clear of those texts. Returns the limits."""
    used = table.dropna()
    used = used[used["used"]]
    size = MS if case == "monthly" else MS_DAILY_SCATTER
    ax.plot(used["spi"], used["z"], "o", c=ANOMALY, ms=size, mew=0, zorder=3)
    ends = np.array([used["spi"].min(), used["spi"].max()])
    fitted = stats["intercept"] + stats["slope"] * ends
    fit, = ax.plot(ends, fitted, c=FIT_COLOR, lw=LW_FIT, zorder=4, label="OLS linear fit")
    identity = ax.axline((0, 0), slope=1, c=REF_COLOR, lw=LW_REF, ls=(0, (4, 2)), label="1:1")
    legend = ax.legend(handles=[fit, identity], loc="upper left", handlelength=1, labelspacing=0.3)
    result = ax.annotate(f"R² = {stats['r2']:.2f}", (1, 0), xycoords="axes fraction",
                         xytext=(-5, 5), textcoords="offset points", ha="right", va="bottom")
    values = np.r_[used[["spi", "z"]].to_numpy().ravel(), fitted]
    center = (values.min() + values.max()) / 2
    half = (values.max() - values.min()) / 2 * SIDE / (SIDE - 2 * SCATTER_PAD)
    along = np.linspace(0, 1, 500)[:, None]
    segment = np.column_stack([ends, fitted])
    FigureCanvasAgg(ax.figure).draw()                       # places the legend, which does not move with the limits
    texts = (*legend.get_texts(), *legend.legend_handles, result)  # each one: the 1:1 line may pass beside them
    for half in half + np.arange(0, 5, 0.02):
        limits = (center - half, center + half)
        ax.set_xlim(*limits)
        ax.set_ylim(*limits)
        lines = np.vstack([segment[0] + along * (segment[1] - segment[0]), limits[0] + along * np.full(2, 2 * half)])
        if not covered_points(ax, texts, np.vstack([used[["spi", "z"]].to_numpy(), lines]), size / 2 + 1):
            break
    else:
        raise RuntimeError(f"{case} scatter: no limits keep the points clear of the legend")
    for axis in (ax.xaxis, ax.yaxis):
        axis.set_major_locator(MultipleLocator(1))
    ax.set_xlabel(CASES[case]["spi"], labelpad=2)
    if case == "monthly":
        ax.set_ylabel("GW anomalies", labelpad=1)
    ax.grid()
    return limits


def rain_depth_panel(ax, depth, rain90, rain15):
    """Modeled depth (left axis, inverted) over the accumulated rain (right axis, from 0), with the legend at the top."""
    rain = ax.twinx()
    ax.set_zorder(rain.get_zorder() + 1)                    # the depth stays on top
    ax.patch.set_visible(False)
    rain.plot(rain15, c=PURPLE, lw=LW_MINOR)
    rain.plot(rain90, c=AMBER, lw=LW_SERIES)
    ax.plot(depth, c=SITE_COLORS["North"], lw=LW_SERIES)
    height = LOW3_TOP - LOW3_BOTTOM
    rain.set_ylim(0, max(rain90.max(), rain15.max()) * height / (height - ROW))
    rain.yaxis.set_major_locator(MaxNLocator(5))
    rain.set_yticks([t for t in rain.get_yticks() if 0 <= t <= rain.get_ylim()[1]])
    _depth_limits(ax, depth.to_numpy(), height, ROW)
    ax.set_yticks(np.arange(np.ceil(depth.min() / 10) * 10, depth.max(), 10))
    ax.set_xlim(LOW_WINDOW_START, depth.index.max())
    ax.xaxis.set_major_locator(mdates.YearLocator())
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    ax.grid()
    ax.legend(handles=[Line2D([], [], c=SITE_COLORS["North"], lw=LW_SERIES, label="Modeled GW depth"),
                       Line2D([], [], c=AMBER, lw=LW_SERIES, label=f"3-month rainfall, lagged {RAIN_LAG} months"),
                       Line2D([], [], c=PURPLE, lw=LW_MINOR, label="15-day rainfall, no lag")], loc="upper center", ncols=3,
              handlelength=1.6, columnspacing=2.2)
    return rain


def agu_figure3(pairs, depth, rain90, rain15):
    """Top: series and scatter of the monthly (left) and daily (right) cases over WINDOW, each panel with limits fitted to
    its data. Bottom: modeled depth and accumulated rain.

    pairs: see standardized_pairs (whole record); depth, rain90, rain15: see modeled_rain_level."""
    fig = Figure(figsize=(W1 / 2.54, H3 / 2.54))
    window = {case: table[WINDOW[0]:WINDOW[1]] for case, table in pairs.items()}
    for i, (case, table) in enumerate(window.items()):
        left = LEFT3 + i * (SERIES3 + SIDE + 2 * TOP_GAP)
        stats = pair_statistics(table)
        series = _axes(fig, left, TOP3_BOTTOM, SERIES3, SIDE)
        observed_series_panel(series, table, case, stats)
        fit_series_limits(series)
        scatter_panel(_axes(fig, left + SERIES3 + TOP_GAP, TOP3_BOTTOM, SIDE, SIDE), table, case, stats)
    low_ax = _axes(fig, LEFT3, LOW3_BOTTOM, W1 - LEFT3 - RIGHT3, LOW3_TOP - LOW3_BOTTOM)
    rain_depth_panel(low_ax, depth, rain90, rain15)
    middle = (LOW3_BOTTOM + LOW3_TOP) / 2 / H3
    fig.text(0.15 / W1, middle, "GW depth (cm)", rotation=90, ha="left", va="center")
    fig.text(1 - 0.2 / W1, middle, "Precipitation (mm)", rotation=90, ha="right", va="center")
    return fig


# ---------------------------------------------------------------- BUILD
def _save(fig, name):
    for suffix in ("png", "pdf"):
        fig.savefig(OUT_DIR / f"{name}.{suffix}", dpi=300, facecolor="white", transparent=False)
    png = OUT_DIR / f"{name}.png"
    with Image.open(png) as image:
        opaque = image.convert("RGB")                       # no alpha channel
    opaque.save(png, dpi=(300, 300))


def _extent(ax, width, height):
    box = ax.get_position()
    return (f"x {box.x0 * width:.4f} to {box.x1 * width:.4f}, y {box.y0 * height:.4f} to {box.y1 * height:.4f} cm")


if __name__ == "__main__":
    setup_fonts()
    print("font:", font_manager.findfont("Montserrat", fallback_to_default=False))
    metrics, preds = load_data()

    # r and alpha recomputed from the predictions (population standard deviation, as in functions/evaluation.py).
    worst = 0
    for site, (label, _) in SITES.items():
        for period, table in preds[site].items():
            rows = metrics[(metrics["site"] == label) & (metrics["period"] == period)].set_index("model")
            assert set(rows.index) == set(MODELS), f"{label} {period}: missing models"
            for model, row in rows.iterrows():
                r = np.corrcoef(table["observed"], table[model])[0, 1]
                alpha = table[model].std(ddof=0) / table["observed"].std(ddof=0)
                diff = max(abs(r - row["r"]), abs(alpha - row["alpha"]))
                worst = max(worst, diff)
                if not diff < 1e-6:
                    print(f"MISMATCH {label} {period} {model}: r {r:.6f} vs {row['r']:.6f}, "
                          f"alpha {alpha:.6f} vs {row['alpha']:.6f}")
            days = (table.index.max() - table.index.min()).days + 1
            print(f"{label} {period}: {table.index.min().date()} to {table.index.max().date()}, {len(table)} rows, "
                  f"{days - len(table)} missing days, sd_obs {table['observed'].std(ddof=0):.3f} cm")
    print(f"largest |difference| of r / alpha against the metrics CSVs: {worst:.1e}")
    print(metrics[["site", "period", "model", "r", "alpha"]].round(3).to_string(index=False))

    fig = agu_figure(metrics, preds)
    _save(fig, "AGU_figure")

    # Centered RMSE read from the drawn geometry (distance to the observed point times sd_obs) against the data.
    worst = 0
    points = {line.get_label(): line.get_xydata() for line in fig.axes[0].lines}
    for site, (label, _) in SITES.items():
        for period, table in preds[site].items():
            sd = table["observed"].std(ddof=0)
            for model in MODELS:
                read = sd * np.hypot(*(points[f"{label} {model} {period}"][0] - (1, 0)))
                data = (table[model] - table["observed"]).std(ddof=0)
                worst = max(worst, abs(read - data))
    for d in CRMSE_LABELS:
        worst = max(worst, np.abs(np.hypot(*(points[f"cRMSE {d:g}"] - (1, 0)).T) - d).max())
    print(f"largest cRMSE difference (points in cm, arcs normalized): {worst:.1e}")
    for name, ax in zip(("Taylor", "South", "North"), fig.axes):
        print(f"figure 1 {name}: {_extent(ax, W1, H1)}")

    table = pd.read_csv(cfg.OUTPUTS_DIR / "sdh1" / "raw_target_raw_inputs" / "hold_1y" / "08_predictions" /
                        "predictions.csv", index_col=0, parse_dates=True)
    pred, observed = table["pred"], table["observed"].dropna()
    combined = combine_series(pred, observed)
    start = observed.index.min()
    assert combined.index.is_unique and combined[start:].equals(observed)
    assert combined[:start - pd.Timedelta(days=1)].equals(pred[:start - pd.Timedelta(days=1)])
    print(f"figure 2: predictions {pred.index.min().date()} to {(start - pd.Timedelta(days=1)).date()}, observations "
          f"{start.date()} to {observed.index.max().date()} ({len(observed)} days, "
          f"{(observed.index.max() - start).days + 1 - len(observed)} missing); depth {combined.min():.1f} to "
          f"{combined.max():.1f} cm")
    lab = rgb_to_lab(pastel_cmap().colors)
    d_l, d_e = np.diff(lab[:, 0]), np.linalg.norm(np.diff(lab, axis=0), axis=1)
    print(f"colormap: L* {lab[0, 0]:.2f} to {lab[-1, 0]:.2f}, steps of L* {d_l.min():.4f} to {d_l.max():.4f} "
          f"(monotonic: {(d_l < 0).all()}), CIE76 step {d_e.min():.4f} to {d_e.max():.4f}")
    fig = agu_figure2(pred, observed)
    _save(fig, "AGU_figure2")
    # The glyphs of the name of the observed days against the dashed box of their row.
    FigureCanvasAgg(fig).draw()
    heat = fig.axes[0]
    note = next(t for t in heat.texts if t.get_text() == "Observed values")
    assert note.get_fontsize() == FS, "name of the observed days: size"
    ink = TextPath((0, 0), note.get_text(), size=FS, prop=note.get_fontproperties()).get_extents()
    box = next(b for b in (p.get_window_extent() for p in heat.patches)
               if b.y0 < heat.transData.transform((0, LABELED_YEAR))[1] < b.y1
               and b.x0 < note.get_window_extent().x0 < b.x1)
    base_y = heat.transData.transform((0, LABELED_YEAR))[1] - (ink.y0 + ink.y1) / 2 * fig.dpi / 72       # baseline
    margin = min(base_y + ink.y0 * fig.dpi / 72 - box.y0, box.y1 - base_y - ink.y1 * fig.dpi / 72) / fig.dpi * 2.54
    side = (box.width - ink.width * fig.dpi / 72) / 2 / fig.dpi * 2.54
    assert margin > HALO_OBSERVED / 2 * 2.54 / 72 and side > 0, "name of the observed days outside its box"
    print(f"figure 2 'Observed values' at {note.get_fontsize():g} pt: box {box.height / fig.dpi * 2.54:.3f} cm high, glyphs "
          f"{ink.height * 2.54 / 72:.3f} cm, {margin:.3f} cm above and below, {side:.2f} cm at each side")
    for name, ax in zip(("heatmap", "annual cycle", "colorbar"), fig.axes):
        print(f"figure 2 {name}: {_extent(ax, W2, H2)}")

    base = cfg.OUTPUTS_DIR / "sdh1" / "raw_target_raw_inputs" / "hold_1y"
    pairs = standardized_pairs(base)
    # The whole record against the tables of step 10 (inputs rounded to 4 decimals).
    tables = base / "10_validation_rain" / "tables" / "observed"
    for case, name, columns in (("monthly", "slope_spi3_k6.csv", {"n": "n", "r": "r"}),
                                ("daily", "spi15d_lag0_correlations.csv",
                                 {"n": "n", "r": "pearson_r", "rs": "spearman_rho"})):
        saved = pd.read_csv(tables / name)
        full = pair_statistics(pairs[case])
        slopes = pd.read_csv(tables / ("slope_spi3_k6.csv" if case == "monthly" else "slope_spi15d_k0.csv"),
                             index_col="scenario").loc[CASES[case]["used"]]
        assert full["n_used"] == slopes["n"], f"{case}: n {full['n_used']} vs {slopes['n']} of the OLS table"
        diff = max(abs(full["slope"] - slopes["slope_ols"]), abs(full["intercept"] - slopes["intercept_ols"]))
        assert diff < 1e-3, f"{case}: OLS difference {diff}"
        print(f"figure 3 {case}: OLS of the whole record, {CASES[case]['used']}: z = {full['intercept']:+.4f} "
              f"{full['slope']:+.4f} SPI (table {slopes['intercept_ols']:+.4f} {slopes['slope_ols']:+.4f}, largest "
              f"difference {diff:.1e})")
        worst = 0
        for key, row in zip(("all", "used"), saved.to_dict("records")):
            assert full[f"n_{key}"] == row[columns["n"]], f"{case} {key}: n {full[f'n_{key}']} vs {row[columns['n']]}"
            worst = max([worst] + [abs(full[f"{k}_{key}"] - row[c]) for k, c in columns.items() if k != "n"])
        assert worst < 1e-3, f"{case}: difference {worst} against {name}"
        print(f"figure 3 {case}: largest difference of the whole record against {name}: {worst:.1e}")
        for label, table in (("window", pairs[case][WINDOW[0]:WINDOW[1]]), ("whole record", pairs[case])):
            st, valid = pair_statistics(table), table.dropna()
            print(f"  {label} {valid.index.min().date()} to {valid.index.max().date()}: Spearman r all {st['rs_all']:.4f} "
                  f"(n = {st['n_all']}), {CASES[case]['used']} {st['rs_used']:.4f} (n = {st['n_used']}); Pearson r all "
                  f"{st['r_all']:.4f}, used {st['r_used']:.4f}; OLS of the used pairs: z = {st['intercept']:+.4f} "
                  f"{st['slope']:+.4f} SPI, R² {st['r2']:.4f}; R² of all pairs {st['r_all'] ** 2:.4f}")
        drawn = pairs[case][WINDOW[0]:WINDOW[1]]
        print(f"  drawn: z {drawn['z'].count()} values to {drawn['z'].last_valid_index().date()}, SPI "
              f"{drawn['spi'].count()} to {drawn['spi'].last_valid_index().date()}")
    depth, rain90, rain15 = modeled_rain_level(base)
    for label, series in (("modeled depth (cm)", depth), ("90-day rain, lagged (mm)", rain90),
                          ("15-day rain (mm)", rain15)):
        print(f"figure 3 {label}: {series.index.min().date()} to {series.index.max().date()}, n = {series.count()}, "
              f"missing {int(series.isna().sum())}, range {series.min():.2f} to {series.max():.2f}")
    # The lagged 90-day rain against the accumulation of the daily rain at t − RAIN_LAG months.
    daily_rain = pd.read_csv(base / "10_validation_rain" / "tables" / "precip_accumulated.csv", index_col=0,
                             parse_dates=True)["precip_mm"]
    for t in rain90.index[::500]:
        source = t - pd.DateOffset(months=RAIN_LAG)
        if (source + pd.DateOffset(months=RAIN_LAG)) == t:
            assert np.isclose(rain90[t], daily_rain[source - pd.Timedelta(days=89):source].sum()), t
    fig = agu_figure3(pairs, depth, rain90, rain15)
    _save(fig, "AGU_figure3")
    FigureCanvasAgg(fig).draw()
    renderer = fig.canvas.get_renderer()
    cm_px = fig.dpi / 2.54
    for case, ax in zip(CASES, (fig.axes[0], fig.axes[2])):
        legend, result = ax.get_legend(), ax.texts[0]
        points = drawn_points(ax)
        points = points[np.isfinite(points).all(axis=1)]
        hidden = covered_points(ax, (*legend.get_texts(), *legend.legend_handles, result), points, 1)
        low, high = ax.get_ylim()
        assert not hidden and ((points[:, 1] > low) & (points[:, 1] < high)).all(), f"{case} series: data covered"
        rows = {round(t.get_window_extent(renderer).y0) for t in legend.get_texts()}
        assert max(rows) - min(rows) < 0.2 * cm_px, f"{case} series: legend in more than one row"
        panel, box, text = (a.get_window_extent(renderer) for a in (ax, legend, result))
        assert box.x0 > panel.x0 and box.x1 < panel.x1 and text.x0 > panel.x0, f"{case} series: text outside"
        assert bool(ax.get_ylabel()) == (case == "monthly"), f"{case} series: y label"
        top_free = (panel.y1 - ax.transData.transform((0, np.nanmax(points[:, 1])))[1]) / cm_px
        bottom_free = (ax.transData.transform((0, np.nanmin(points[:, 1])))[1] - panel.y0) / cm_px
        print(f"figure 3 {case} series: '{result.get_text()}'; legend {box.width / cm_px:.2f} cm wide, "
              f"{(box.x0 - panel.x0) / cm_px:.2f} cm from each side; data free of {top_free:.2f} cm at the top, "
              f"{bottom_free:.2f} cm at the bottom")
    for case, ax in zip(CASES, (fig.axes[1], fig.axes[3])):
        legend, result = ax.get_legend(), ax.texts[0]
        points = ax.lines[0].get_xydata()
        hidden = covered_points(ax, (*legend.get_texts(), *legend.legend_handles, result), points, 1)
        low, high = ax.get_xlim()
        assert not hidden and ((points > low) & (points < high)).all(), f"{case} scatter: points covered or outside"
        print(f"figure 3 {case} scatter: {len(points)} points, none outside or under a text")
    # Gaps between the top axes, and what the y labels and tick labels of each take of the gap at its left.
    top = [ax.get_window_extent(renderer) for ax in fig.axes[:4]]
    gaps = [(b.x0 - a.x1) / cm_px for a, b in zip(top, top[1:])]
    low = fig.axes[4].get_window_extent(renderer)
    assert np.ptp(gaps) < 1e-6 and np.isclose(top[0].width, top[2].width) and np.isclose(top[1].width, top[3].width)
    assert np.isclose(low.x0, top[0].x0) and np.isclose(low.x1, top[3].x1), "bottom panel not aligned"
    for name, ax, box, previous in zip(("b", "c", "d"), fig.axes[1:4], top[1:], top):
        left = ax.yaxis.get_tightbbox(renderer).x0
        print(f"figure 3 gap left of {name}: {(box.x0 - previous.x1) / cm_px:.3f} cm, of which labels take "
              f"{(box.x0 - left) / cm_px:.2f} cm and {(left - previous.x1) / cm_px:.2f} cm stay free")
    names = ("monthly series", "monthly scatter", "daily series", "daily scatter", "modeled", "rain axis")
    for name, ax in zip(names[:4], fig.axes):
        drawn = f"x {ax.get_xlim()[0]:.3f} to {ax.get_xlim()[1]:.3f}" if "scatter" in name else "x the window"
        print(f"figure 3 {name} limits: {drawn}, y {ax.get_ylim()[0]:.3f} to {ax.get_ylim()[1]:.3f}")
    for name, ax in zip(names, fig.axes):
        print(f"figure 3 {name}: {_extent(ax, W1, H3)}")
