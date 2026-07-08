#!/usr/bin/env python3
"""Generate per-site map and time-series figures for selected analytes."""

import argparse
import math
import os
import glob

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")
os.environ["PROJ_NETWORK"] = "OFF"

import geopandas as gpd
import matplotlib
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle

matplotlib.use("Agg")

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
DEFAULT_ROOT = SCRIPT_DIR
DEFAULT_OUT = os.path.join(DEFAULT_ROOT, "OUTPUT", "Task 3")

ANALYTES = [
    "no23_mgl",
    "so4_mgl",
    "cl_mgl",
    "na_mgl",
    "ca_mgl",
    "fl_mgl"
]


SOURCE_COLORS = {
    "lake": "#1f77b4",
    "groundwater": "#2ca02c",
    "streams": "#ff7f0e",
}


def _beta_continued_fraction(a, b, x):
    """Evaluate the continued-fraction term used by the incomplete beta function."""
    max_iter = 200
    eps = 3e-14
    fpmin = 1e-300
    qab = a + b
    qap = a + 1.0
    qam = a - 1.0
    c = 1.0
    d = 1.0 - qab * x / qap
    if abs(d) < fpmin:
        d = fpmin
    d = 1.0 / d
    h = d
    for m in range(1, max_iter + 1):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        if abs(d) < fpmin:
            d = fpmin
        c = 1.0 + aa / c
        if abs(c) < fpmin:
            c = fpmin
        d = 1.0 / d
        h *= d * c

        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        if abs(d) < fpmin:
            d = fpmin
        c = 1.0 + aa / c
        if abs(c) < fpmin:
            c = fpmin
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < eps:
            break
    return h


def _regularized_incomplete_beta(a, b, x):
    """Compute the regularized incomplete beta function for Student t probabilities."""
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    bt = math.exp(math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b) + a * math.log(x) + b * math.log(1.0 - x))
    if x < (a + 1.0) / (a + b + 2.0):
        return bt * _beta_continued_fraction(a, b, x) / a
    return 1.0 - bt * _beta_continued_fraction(b, a, 1.0 - x) / b


def _student_t_two_sided_pvalue(t_stat, df):
    """Return a two-sided Student t-test p-value for a t statistic and degrees of freedom."""
    if df <= 0:
        return float("nan")
    x = df / (df + t_stat * t_stat)
    ib = _regularized_incomplete_beta(df / 2.0, 0.5, x)
    cdf = 1.0 - 0.5 * ib if t_stat >= 0 else 0.5 * ib
    return max(0.0, min(1.0, 2.0 * min(cdf, 1.0 - cdf)))


def fit_line_numeric_date(x_dates, y_vals):
    """Fit a linear trend against elapsed days and return slope, intercept, and p-value."""
    if len(x_dates) < 3:
        return None
    x = np.array([(d - x_dates[0]).days for d in x_dates], dtype=float)
    y = np.array(y_vals, dtype=float)

    x_mean = float(np.mean(x))
    y_mean = float(np.mean(y))
    sxx = float(np.sum((x - x_mean) ** 2))
    if sxx <= 0:
        return None

    sxy = float(np.sum((x - x_mean) * (y - y_mean)))
    slope = sxy / sxx
    intercept = y_mean - slope * x_mean

    yhat = intercept + slope * x
    resid = y - yhat
    df = len(x) - 2
    sse = float(np.sum(resid**2))

    if df <= 0:
        p_value = float("nan")
    else:
        mse = sse / df
        se_slope = math.sqrt(mse / sxx) if mse >= 0 else float("nan")
        if se_slope == 0:
            p_value = 0.0 if abs(slope) > 0 else 1.0
        else:
            p_value = _student_t_two_sided_pvalue(slope / se_slope, df)

    return {"slope": slope, "intercept": intercept, "x_ref": x_dates[0], "p_value": p_value}


def ensure_dir(path):
    """Create an output directory when it does not already exist."""
    os.makedirs(path, exist_ok=True)


def sanitize_filename(text):
    """Convert arbitrary text into a filesystem-safe filename fragment."""
    keep = "-_.()abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789"
    return "".join(ch if ch in keep else "_" for ch in str(text))


def read_spatial_layers(root):
    """Read model, reservation, and site layers and project them to Web Mercator."""
    model_path = os.path.join(root, "DATA", "shapefile", "Model_boundary_2_10_23.shp")
    reservation_path = os.path.join(root, "DATA", "shapefile", "Reservation_Boundary.shp")
    meta_path = os.path.join(root, "DATA", "meta_trend_wqd_V3.csv")


    model = gpd.read_file(model_path).to_crs(epsg=4269).to_crs(epsg=3857)
    reservation = gpd.read_file(reservation_path).to_crs(epsg=4269).to_crs(epsg=3857)

    meta = pd.read_csv(meta_path)
    meta["source"] = meta["source"].fillna("unknown").astype(str).str.lower()

    meta["lat"] = pd.to_numeric(meta["lat"], errors="coerce")
    meta["long"] = pd.to_numeric(meta["long"], errors="coerce")
    meta = meta[meta["lat"].notna() & meta["long"].notna()].copy()

    sites = gpd.GeoDataFrame(meta, geometry=gpd.points_from_xy(meta["long"], meta["lat"]), crs="EPSG:4269").to_crs(epsg=3857)

    return model, reservation, sites


def get_bounds_with_padding(
    model_gdf,
    reservation_gdf,
    sites_gdf,
    pad_frac=0.08,
    zoom_factor=0.62,
    y_shift_frac=0.06,
):
    """Compute a padded map extent centered on the model boundary."""
    all_bounds = np.array([
        model_gdf.total_bounds,
        reservation_gdf.total_bounds,
        sites_gdf.total_bounds,
    ])
    minx = float(np.nanmin(all_bounds[:, 0]))
    miny = float(np.nanmin(all_bounds[:, 1]))
    maxx = float(np.nanmax(all_bounds[:, 2]))
    maxy = float(np.nanmax(all_bounds[:, 3]))

    padx = (maxx - minx) * pad_frac
    pady = (maxy - miny) * pad_frac
    span_x = (maxx - minx) + 2 * padx
    span_y = (maxy - miny) + 2 * pady


    model_minx, model_miny, model_maxx, model_maxy = model_gdf.total_bounds
    cx = (float(model_minx) + float(model_maxx)) / 2.0
    cy = (float(model_miny) + float(model_maxy)) / 2.0
    half_w = (span_x * zoom_factor) / 2.0
    half_h = (span_y * zoom_factor) / 2.0

    cy = cy + (span_y * y_shift_frac)
    return (cx - half_w, cx + half_w, cy - half_h, cy + half_h)


def style_axes_frame(ax):
    """Apply the standard black frame styling to a matplotlib axis."""
    for spine in ax.spines.values():
        spine.set_linewidth(2)
        spine.set_color("black")


def draw_compass(ax):
    """Draw a north arrow in the map panel."""

    x = 0.08
    y0 = 0.08
    y1 = 0.20
    ax.annotate(
        "",
        xy=(x, y1),
        xytext=(x, y0),
        xycoords="axes fraction",
        arrowprops=dict(arrowstyle="-|>", color="black", lw=2, shrinkA=0, shrinkB=0),
        zorder=10,
    )
    ax.text(x, y1 + 0.03, "N", transform=ax.transAxes, ha="center", va="bottom", fontsize=14, fontweight="bold")


def plot_map_panel(ax, model_gdf, reservation_gdf, sites_gdf, site_points_gdf, bounds, hydro_gdf=None, lakes_gdf=None):
    """Draw the site locator map with boundaries, hydrography, and selected-site markers."""
    ax.set_facecolor("white")
    minx, maxx, miny, maxy = bounds

    model_gdf.plot(ax=ax, facecolor="#e9eef4", edgecolor="black", linewidth=3, zorder=1)
    reservation_gdf.boundary.plot(ax=ax, color="#1b5e20", linewidth=3, zorder=2)
    has_hydro = hydro_gdf is not None and len(hydro_gdf) > 0
    has_lakes = lakes_gdf is not None and len(lakes_gdf) > 0
    if has_lakes:
        lakes_gdf.plot(ax=ax, facecolor="#9fd3ff", edgecolor="#3f88c5", linewidth=0.5, alpha=0.55, zorder=2.2)
    if has_hydro:
        hydro_gdf.plot(ax=ax, color="#4f97cf", linewidth=1.2, alpha=0.95, zorder=2.5)

    for src in ["streams", "groundwater", "lake"]:
        subset = sites_gdf[sites_gdf["source"] == src]
        if len(subset):
                subset.plot(ax=ax, marker="o", markersize=25, color=SOURCE_COLORS[src], edgecolor="none", zorder=3)

    if len(site_points_gdf):
        for src in ["streams", "groundwater", "lake", "unknown"]:
            subset = site_points_gdf[site_points_gdf["source"] == src]
            if len(subset):
                ax.scatter(
                    subset.geometry.x,
                    subset.geometry.y,
                    marker="*",
                    s=380,
                    c=SOURCE_COLORS.get(src, "#444444"),
                    edgecolors="#d62728",
                    linewidths=1.5,
                    zorder=5,
                )

    ax.set_xlim(minx, maxx)
    ax.set_ylim(miny, maxy)
    ax.set_xticks([])
    ax.set_yticks([])
    style_axes_frame(ax)
    draw_compass(ax)

    handles = [
        Line2D([0], [0], marker="o", linestyle="", markersize=11.25, markerfacecolor=SOURCE_COLORS["streams"], markeredgecolor="none", label="Streams"),
        Line2D([0], [0], marker="o", linestyle="", markersize=11.25, markerfacecolor=SOURCE_COLORS["groundwater"], markeredgecolor="none", label="Groundwater"),
        Line2D([0], [0], marker="o", linestyle="", markersize=11.25, markerfacecolor=SOURCE_COLORS["lake"], markeredgecolor="none", label="Lake"),
        Line2D([0], [0], marker="*", linestyle="", markersize=16.25, markerfacecolor="#dddddd", markeredgecolor="#d62728", markeredgewidth=1.5, label="Selected Site"),
    ]
    if has_hydro:
        handles.append(Line2D([0], [0], color="#4f97cf", linewidth=1.8, label="Rivers/Streams"))
    if has_lakes:
        handles.append(Rectangle((0, 0), 1, 1, facecolor="#9fd3ff", edgecolor="#3f88c5", linewidth=1.2, alpha=0.55, label="Lakes/Waterbodies"))
    handles.extend([
        Line2D([0], [0], color="black", linewidth=3, label="Model Boundary"),
        Line2D([0], [0], color="#1b5e20", linewidth=3, label="Reservation Boundary"),
    ])
    ax.legend(handles=handles, loc="upper right", frameon=False, fontsize=13)


def plot_trend_panel(ax, trend_site_df, analyte):
    """Draw the time-series panel and fitted trend line for one site and analyte."""
    site_sorted = trend_site_df.sort_values("sample_date").copy()
    site_sorted[analyte] = pd.to_numeric(site_sorted[analyte], errors="coerce")
    dff = site_sorted[["sample_date", analyte]].dropna()

    if len(dff):
        t0 = dff["sample_date"].min()
        t1 = dff["sample_date"].max()
        if t0 == t1:
            t0 = t0 - pd.Timedelta(days=180)
            t1 = t1 + pd.Timedelta(days=180)
        else:
            pad = (t1 - t0) * 0.05
            t0 = t0 - pad
            t1 = t1 + pad

        ymax = float(np.nanmax(dff[analyte].to_numpy(dtype=float)))
        ymax = 1.0 if ymax <= 0 else ymax * 1.1
    else:
        t0 = pd.Timestamp("2000-01-01")
        t1 = pd.Timestamp("2001-01-01")
        ymax = 1.0

    ymin = 0.0

    if len(dff):
        src = str(site_sorted["source"].dropna().iloc[0]).lower() if site_sorted["source"].notna().any() else "unknown"
        pcolor = SOURCE_COLORS.get(src, "#222222")
        ax.plot(dff["sample_date"], dff[analyte], color="#222222", linewidth=1.8, zorder=3)
        ax.scatter(dff["sample_date"], dff[analyte], color=pcolor, s=54, zorder=4)

    slope_text = "NA"
    pvalue_text = "NA"
    if len(dff) >= 3:
        fit = fit_line_numeric_date(list(dff["sample_date"]), list(dff[analyte]))
        if fit is not None:
            slope = float(fit["slope"])
            slope_text = f"{slope:.4g}"
            pval = fit["p_value"]
            pvalue_text = f"{pval:.3g}" if pd.notna(pval) else "NA"

            x_ref = fit["x_ref"]
            x_line = np.array([(t0 - x_ref).days, (t1 - x_ref).days], dtype=float)
            y_line = slope * x_line + float(fit["intercept"])
            ax.plot([t0, t1], [y_line[0], y_line[1]], color="#6f6f6f", linewidth=2, zorder=5)

    ax.set_xlim(t0, t1)
    ax.set_ylim(ymin, ymax)
    ax.grid(True, color="#ececec", linewidth=1.6)
    style_axes_frame(ax)

    ax.set_title("Time Series", fontsize=18, pad=10)
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m-%d"))
    ax.tick_params(axis="x", labelrotation=25, labelsize=16)
    ax.tick_params(axis="y", labelsize=16)
    ax.set_ylabel("")
    ax.text(-0.11, 1.01, analyte, transform=ax.transAxes, va="bottom", ha="left", fontsize=18)

    ax.text(0.02, 0.99, f"# of analyte observations: {len(dff)}", transform=ax.transAxes, va="top", ha="left", fontsize=18)
    ax.text(0.98, 0.99, f"Slope: {slope_text}\np-value: {pvalue_text}", transform=ax.transAxes, va="top", ha="right", fontsize=14)


def compute_trend_stats(trend_site_df, analyte):
    """Compute observation count, slope, and p-value for one site-analyte trend."""
    site_sorted = trend_site_df.sort_values("sample_date").copy()
    site_sorted[analyte] = pd.to_numeric(site_sorted[analyte], errors="coerce")
    dff = site_sorted[["sample_date", analyte]].dropna()

    stats = {"N": int(len(dff)), "slope": np.nan, "p-value": np.nan}
    if len(dff) >= 3:
        fit = fit_line_numeric_date(list(dff["sample_date"]), list(dff[analyte]))
        if fit is not None:
            stats["slope"] = float(fit["slope"])
            stats["p-value"] = fit["p_value"]
    return stats


def render_site_figure(
    out_path,
    site_id,
    analyte,
    trend_site_df,
    model_gdf,
    reservation_gdf,
    sites_gdf,
    site_points_gdf,
    bounds,
    hydro_gdf,
    lakes_gdf,
    data_source_note,
):
    """Render and save the combined map and time-series figure for one site-analyte pair."""
    fig, (ax_map, ax_ts) = plt.subplots(1, 2, figsize=(18, 10), gridspec_kw={"width_ratios": [1.05, 1.25]})

    plot_map_panel(
        ax_map,
        model_gdf,
        reservation_gdf,
        sites_gdf,
        site_points_gdf,
        bounds,
        hydro_gdf=hydro_gdf,
        lakes_gdf=lakes_gdf,
    )
    plot_trend_panel(ax_ts, trend_site_df, analyte)

    fig.suptitle(f"Site {site_id} | {analyte}", fontsize=22, y=0.98)
    fig.tight_layout(rect=[0, 0, 1, 0.965])
    if data_source_note:
        bbox = ax_map.get_position()
        fig.text(
            bbox.x0,
            max(0.01, bbox.y0 - 0.02),
            data_source_note,
            ha="left",
            va="top",
            fontsize=8,
            color="#333333",
        )
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


def load_hydro_layer(root):
    """Find and load a local line hydrography shapefile when one is available."""
    shp_dir = os.path.join(root, "DATA", "shapefile")
    candidates = []
    patterns = ["*stream*.shp", "*river*.shp", "*flowline*.shp", "*hydro*.shp", "*water*.shp", "*nhd*.shp"]
    for p in patterns:
        candidates.extend(glob.glob(os.path.join(shp_dir, p)))
    candidates = sorted(set(candidates))

    for path in candidates:
        try:
            gdf = gpd.read_file(path)
            if len(gdf) == 0:
                continue
            gtype = set(gdf.geometry.geom_type.dropna().astype(str).str.lower().unique())
            if not gtype.intersection({"linestring", "multilinestring"}):
                continue
            if gdf.crs is None:
                continue
            return gdf.to_crs(epsg=3857), path
        except Exception:
            continue
    return None, None


def load_lakes_layer(root):
    """Find and load a local polygon lakes or waterbodies shapefile when one is available."""
    shp_dir = os.path.join(root, "DATA", "shapefile")
    candidates = []
    patterns = ["*areawater*.shp", "*lake*.shp", "*lakes*.shp", "*waterbody*.shp", "*water*.shp", "*nhd*.shp"]
    for p in patterns:
        candidates.extend(glob.glob(os.path.join(shp_dir, p)))
    candidates = sorted(set(candidates))

    for path in candidates:
        try:
            gdf = gpd.read_file(path)
            if len(gdf) == 0:
                continue
            gtype = set(gdf.geometry.geom_type.dropna().astype(str).str.lower().unique())
            if not gtype.intersection({"polygon", "multipolygon"}):
                continue
            if gdf.crs is None:
                continue
            return gdf.to_crs(epsg=3857), path
        except Exception:
            continue
    return None, None


def subset_layer_to_bounds(gdf, bounds):
    """Return only layer features whose bounding boxes overlap the map extent."""
    if gdf is None or len(gdf) == 0:
        return gdf

    layer_bounds = gdf.bounds
    finite = np.isfinite(layer_bounds[["minx", "miny", "maxx", "maxy"]].to_numpy()).all(axis=1)
    minx, maxx, miny, maxy = bounds
    overlaps = (
        finite
        & (layer_bounds["maxx"] >= minx)
        & (layer_bounds["minx"] <= maxx)
        & (layer_bounds["maxy"] >= miny)
        & (layer_bounds["miny"] <= maxy)
    )
    return gdf[overlaps].copy()


def main():
    """Parse options, build site-analyte figures, and write trend summary outputs."""
    parser = argparse.ArgumentParser(description="Generate map + trend figures using geopandas + matplotlib.")
    parser.add_argument("--root", default=DEFAULT_ROOT, help="Task folder root")
    parser.add_argument("--out", default=DEFAULT_OUT, help="Output folder")
    parser.add_argument("--min-records", type=int, default=3, help="Minimum records for site/analyte")
    parser.add_argument("--limit-sites", type=int, default=0, help="Optional site limit for quick tests")
    args = parser.parse_args()
    args.root = os.path.abspath(args.root)
    args.out = os.path.abspath(args.out)

    plt.rcParams.update(
        {
            "font.size": 13,
            "axes.titlesize": 18,
            "axes.labelsize": 14,
            "xtick.labelsize": 12,
            "ytick.labelsize": 12,
            "legend.fontsize": 13,
            "figure.titlesize": 22,
        }
    )

    ensure_dir(args.out)

    trend_path = os.path.join(args.root, "DATA", "trend_wqd_V4.csv")

    trend = pd.read_csv(trend_path)
    trend["sample_date"] = pd.to_datetime(trend["sample_date"], errors="coerce")

    model_gdf, reservation_gdf, sites_gdf = read_spatial_layers(args.root)
    bounds = get_bounds_with_padding(model_gdf, reservation_gdf, sites_gdf, pad_frac=0.08)
    hydro_gdf, hydro_path = load_hydro_layer(args.root)
    lakes_gdf, lakes_path = load_lakes_layer(args.root)
    hydro_gdf = subset_layer_to_bounds(hydro_gdf, bounds)
    lakes_gdf = subset_layer_to_bounds(lakes_gdf, bounds)
    if hydro_path:
        print(f"Using hydro layer: {hydro_path}")
    else:
        print("No local hydro layer found; skipping rivers/streams line overlay.")
    if lakes_path:
        print(f"Using lakes layer: {lakes_path}")
    else:
        print("No local lakes layer found; skipping lakes/waterbodies overlay.")

    source_lines = []
    if hydro_path:
        source_lines.append(
            "Rivers/Streams: U.S. Census Bureau TIGER/Line LINEARWATER (2025) | https://www2.census.gov/geo/tiger/TIGER2025/LINEARWATER/"
        )
    if lakes_path:
        source_lines.append(
            "Lakes: U.S. Census Bureau TIGER/Line AREAWATER (2025) | https://www2.census.gov/geo/tiger/TIGER2025/AREAWATER/"
        )
    data_source_note = "\n".join(source_lines)

    counts = trend.groupby("sample_id")["sample_date"].apply(lambda s: s.notna().sum())
    sites = sorted([str(sid) for sid, n in counts.items() if n >= args.min_records])
    if args.limit_sites > 0:
        sites = sites[: args.limit_sites]

    trend_by_site = {str(sid): sdf.copy() for sid, sdf in trend.groupby("sample_id")}

    total = 0
    generated_analytes = set()
    trend_stats_rows = []
    for site_id in sites:
        site_df = trend_by_site[site_id].copy()
        site_points = sites_gdf[sites_gdf["sample_id"].astype(str) == site_id].copy()
        src = str(site_points["source"].iloc[0]).lower() if len(site_points) else "unknown"
        site_df["source"] = src

        for analyte in ANALYTES:
            if analyte not in site_df.columns:
                continue
            valid = pd.to_numeric(site_df[analyte], errors="coerce").notna() & site_df["sample_date"].notna()
            if int(valid.sum()) < args.min_records:
                continue

            stats = compute_trend_stats(site_df, analyte)
            out_file = os.path.join(
                args.out,
                f"{sanitize_filename(site_id)}__{sanitize_filename(analyte)}.png",
            )

            render_site_figure(
                out_path=out_file,
                site_id=site_id,
                analyte=analyte,
                trend_site_df=site_df,
                model_gdf=model_gdf,
                reservation_gdf=reservation_gdf,
                sites_gdf=sites_gdf,
                site_points_gdf=site_points,
                bounds=bounds,
                hydro_gdf=hydro_gdf,
                lakes_gdf=lakes_gdf,
                data_source_note=data_source_note,
            )
            total += 1
            generated_analytes.add(analyte)
            trend_stats_rows.append(
                {
                    "sample_id": site_id,
                    "analyte": analyte,
                    "N": stats["N"],
                    "slope": stats["slope"],
                    "p-value": stats["p-value"],
                }
            )

    trend_stats_path = os.path.join(args.out, "trend_stats.csv")
    trend_stats = pd.DataFrame(trend_stats_rows, columns=["sample_id", "analyte", "N", "slope", "p-value"])
    trend_stats.to_csv(trend_stats_path, index=False)

    summary_path = os.path.join(args.out, "run_summary.txt")
    with open(summary_path, "w", encoding="utf-8") as f:
        f.write(f"sites_included={len(sites)}\n")
        f.write(f"analytes={len(generated_analytes)}\n")
        f.write(f"analytes_requested={len(ANALYTES)}\n")
        f.write(f"figure_count={total}\n")

    print(f"Done. Generated {total} figure(s) in {args.out}")


if __name__ == "__main__":
    main()
