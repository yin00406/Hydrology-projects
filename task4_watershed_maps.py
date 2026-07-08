#!/usr/bin/env python3
"""Generate watershed maps and seasonal trend panels comparing upstream and downstream sites."""

import os
import warnings
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")

import geopandas as gpd
import matplotlib
matplotlib.use("Agg")
import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import rasterio
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

SCRIPT_DIR = Path(__file__).resolve().parent

TREND_PATH    = SCRIPT_DIR / "DATA" / "trend_wqd_V4.csv"
META_PATH     = SCRIPT_DIR / "DATA" / "meta_trend_wqd_V3.csv"
WATERSHED_SHP = SCRIPT_DIR / "DATA" / "Straight_and_Shell.shp"
HYDRO_LINEAR  = SCRIPT_DIR / "DATA" / "shapefile" / "mn_tiger2025_linearwater.shp"
HYDRO_AREA    = SCRIPT_DIR / "DATA" / "shapefile" / "mn_tiger2025_areawater.shp"
RASTER_PATH   = SCRIPT_DIR / "DATA" / "2024_lu_reclassified.tif"
OUT_DIR       = SCRIPT_DIR / "OUTPUT" / "Task 4"

CIRCLE_SHP = {
    "Straight River": SCRIPT_DIR / "DATA" / "Straight_River_circle.shp",
    "Shell River":    SCRIPT_DIR / "DATA" / "Shell_River_circle.shp",
}

ANALYTES   = ["na_mgl", "no23_mgl", "so4_mgl"]
WATERSHEDS = ["Straight River", "Shell River"]
SOURCES    = ["groundwater", "lake", "streams"]

SOURCE_MARKERS = {"streams": "o", "groundwater": "s", "lake": "^"}
SOURCE_LABELS  = {"streams": "Streams", "groundwater": "Groundwater", "lake": "Lake"}

ZONE_COLORS = {"up": "red", "down": "#0052FF"}
ZONE_LABELS = {"up": "Upstream", "down": "Downstream"}

GROUP_COLORS_HEX = {
    0: "#FFFFFF", 1: "#B3AFA4", 2: "#38814E", 3: "#DDD83E",
    4: "#AE7229", 5: "#A4CC51", 6: "#B50000", 7: "#5475A8", 8: "#64B3D5",
}
GROUP_NAMES = {
    0: "Fallow", 1: "Legumes", 2: "Nature", 3: "Pasture",
    4: "Row crops", 5: "Small grains", 6: "Urban", 7: "Water", 8: "Wetlands",
}

_cmap_colors = np.ones((256, 4))
for gval, hexc in GROUP_COLORS_HEX.items():
    r, g, b = mcolors.to_rgb(hexc)
    _cmap_colors[gval] = [r, g, b, 1.0]
_cmap_colors[255] = [1.0, 1.0, 1.0, 0.0]
RASTER_CMAP = mcolors.ListedColormap(_cmap_colors)


def sanitize_filename(text):
    """Convert arbitrary text into a filesystem-safe filename fragment."""
    keep = set("-_.()abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789")
    return "".join(ch if ch in keep else "_" for ch in str(text))


def style_axes_frame(ax):
    """Apply the standard black frame styling to a matplotlib axis."""
    for spine in ax.spines.values():
        spine.set_linewidth(2)
        spine.set_color("black")


def draw_compass(ax):
    """Draw a north arrow in the map panel."""
    x, y0, y1 = 0.08, 0.08, 0.20
    ax.annotate("", xy=(x, y1), xytext=(x, y0), xycoords="axes fraction",
                arrowprops=dict(arrowstyle="-|>", color="black", lw=2, shrinkA=0, shrinkB=0), zorder=10)
    ax.text(x, y1 + 0.03, "N", transform=ax.transAxes,
            ha="center", va="bottom", fontsize=14, fontweight="bold")


def classify_sites(sites_gdf, ws_name, ws_polygon):
    """Assign watershed sites to upstream or downstream zones using circle shapefiles."""

    circle = gpd.read_file(CIRCLE_SHP[ws_name]).to_crs(epsg=3857)
    ws_sites = gpd.sjoin(sites_gdf, ws_polygon[["geometry"]], how="inner", predicate="within")
    ws_sites = ws_sites.drop(columns=[c for c in ws_sites.columns if c.startswith("index_")], errors="ignore")

    inside_idx = set(
        gpd.sjoin(ws_sites, circle[["geometry"]], how="inner", predicate="within").index.tolist()
    )
    ws_sites = ws_sites.copy()
    ws_sites["zone"] = ["up" if i in inside_idx else "down" for i in ws_sites.index]
    return ws_sites


def load_all_data():
    """Load trend, site, watershed, hydrography, and lake layers for Task 4."""
    usecols = ["sample_id", "sample_date", "no3_mgl"] + ANALYTES
    trend = pd.read_csv(TREND_PATH, usecols=usecols, low_memory=False)
    trend["sample_date"] = pd.to_datetime(trend["sample_date"], errors="coerce")
    for col in ANALYTES + ["no3_mgl"]:
        trend[col] = pd.to_numeric(trend[col], errors="coerce")
    trend.loc[trend["no3_mgl"].isna(), "no23_mgl"] = np.nan

    meta = pd.read_csv(META_PATH, low_memory=False)
    meta["source"] = meta["source"].str.strip().str.lower().replace({"spring": "groundwater"})

    sites_gdf = gpd.GeoDataFrame(
        meta[["sample_id", "source"]],
        geometry=gpd.points_from_xy(meta["long"], meta["lat"]),
        crs="EPSG:4269",
    ).to_crs(epsg=3857)

    watersheds_gdf = gpd.read_file(WATERSHED_SHP).to_crs(epsg=4269).to_crs(epsg=3857)

    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", category=RuntimeWarning)
        hydro_gdf = gpd.read_file(HYDRO_LINEAR).to_crs(epsg=4269).to_crs(epsg=3857)
        lakes_gdf = gpd.read_file(HYDRO_AREA).to_crs(epsg=4269).to_crs(epsg=3857)

    return trend, sites_gdf, watersheds_gdf, hydro_gdf, lakes_gdf


def _read_raster_for_bounds(ws_polygon_3857):
    """Read the land-use raster window that covers a projected watershed polygon."""
    with rasterio.open(RASTER_PATH) as src:
        src_crs_wkt = src.crs.wkt
    ws_in_src = ws_polygon_3857.to_crs(src_crs_wkt)
    bminx, bminy, bmaxx, bmaxy = ws_in_src.total_bounds
    with rasterio.open(RASTER_PATH) as src:
        pad = 20
        row_min, col_min = src.index(bminx, bmaxy)
        row_max, col_max = src.index(bmaxx, bminy)
        row_min = max(0, row_min - pad)
        col_min = max(0, col_min - pad)
        row_max = min(src.height, row_max + pad)
        col_max = min(src.width,  col_max + pad)
        if row_min >= row_max or col_min >= col_max:
            return None, None
        window = rasterio.windows.Window(col_off=col_min, row_off=row_min,
                                          width=col_max - col_min, height=row_max - row_min)
        arr = src.read(1, window=window)
        t   = src.window_transform(window)
    nrows, ncols = arr.shape
    left, top = t.c, t.f
    right  = left + t.a * ncols
    bottom = top  + t.e * nrows
    corners = gpd.GeoDataFrame(
        geometry=gpd.points_from_xy([left, right], [bottom, top]),
        crs=src_crs_wkt,
    ).to_crs(epsg=3857)
    xs, ys = corners.geometry.x.tolist(), corners.geometry.y.tolist()
    return arr, (min(xs), max(xs), min(ys), max(ys))


def get_map_bounds(ws_polygon, pad_frac=0.15):
    """Compute a padded map extent for a watershed polygon."""
    minx, miny, maxx, maxy = ws_polygon.total_bounds
    dx = (maxx - minx) * pad_frac
    dy = (maxy - miny) * pad_frac
    return minx - dx, maxx + dx, miny - dy, maxy + dy


def draw_map_panel(ax, ws_polygon, ws_sites_source, hydro_gdf, lakes_gdf, bounds):
    """Draw a watershed map with land use, hydrography, and upstream/downstream sites."""
    minx, maxx, miny, maxy = bounds
    ax.set_facecolor("white")

    raster_arr, raster_extent = _read_raster_for_bounds(ws_polygon)
    if raster_arr is not None:
        ax.imshow(raster_arr, extent=raster_extent, cmap=RASTER_CMAP,
                  vmin=0, vmax=255, origin="upper", zorder=0, alpha=0.85)

    ws_polygon.plot(ax=ax, facecolor="none", edgecolor="black", linewidth=3, zorder=2)

    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", category=RuntimeWarning)
        ws_union = ws_polygon.union_all() if hasattr(ws_polygon, "union_all") else ws_polygon.geometry.unary_union
        lakes_clip = lakes_gdf.clip(ws_union)
        hydro_clip = hydro_gdf.clip(ws_union)

    if len(lakes_clip):
        lakes_clip.plot(ax=ax, facecolor="#9fd3ff", edgecolor="#3f88c5", linewidth=0.5, alpha=0.55, zorder=2.2)
    if len(hydro_clip):
        hydro_clip.plot(ax=ax, color="#4f97cf", linewidth=1.2, alpha=0.95, zorder=2.5)

    if len(ws_sites_source):
        src = ws_sites_source["source"].iloc[0]
        marker = SOURCE_MARKERS.get(src, "o")
        for zone in ["up", "down"]:
            subset = ws_sites_source[ws_sites_source["zone"] == zone]
            if len(subset):
                ax.scatter(subset.geometry.x, subset.geometry.y,
                           marker=marker, s=80,
                           facecolors="none", edgecolors=ZONE_COLORS[zone],
                           linewidths=2.0, zorder=5)

    ax.set_xlim(minx, maxx)
    ax.set_ylim(miny, maxy)
    ax.set_xticks([])
    ax.set_yticks([])
    style_axes_frame(ax)
    draw_compass(ax)

    lu_handles = [
        Patch(facecolor=GROUP_COLORS_HEX[g], edgecolor="grey", linewidth=0.5, label=GROUP_NAMES[g])
        for g in range(9)
    ]
    if len(ws_sites_source):
        src = ws_sites_source["source"].iloc[0]
        marker = SOURCE_MARKERS.get(src, "o")
        for zone in ["up", "down"]:
            lu_handles.insert(0, Line2D(
                [0], [0], marker=marker, linestyle="", markersize=9,
                markerfacecolor="none", markeredgecolor=ZONE_COLORS[zone],
                markeredgewidth=1.5, label=ZONE_LABELS[zone],
            ))
    ax.legend(handles=lu_handles, loc="upper right", frameon=True, fontsize=8, framealpha=0.85)


_MONTH_DAYS   = [pd.Timestamp(2001, m, 1).dayofyear for m in range(1, 13)]
_MONTH_LABELS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun",
                 "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]


def draw_trend_panel(ax, trend_df, ws_sites_source, analyte, ws_name, source):
    """Draw day-of-year analyte observations and fitted lines by watershed zone."""
    src_marker = SOURCE_MARKERS.get(source, "o")
    ax.set_xlabel("Day of Year (month-day average across all years)", fontsize=12)
    ax.set_ylabel(analyte, fontsize=13)
    ax.set_title(f"{ws_name} — {analyte} ({SOURCE_LABELS.get(source, source)})", fontsize=14, pad=8)
    ax.grid(True, color="#ececec", linewidth=1.2)
    ax.set_xticks(_MONTH_DAYS)
    ax.set_xticklabels(_MONTH_LABELS)
    ax.set_xlim(1, 365)
    ax.tick_params(axis="x", labelrotation=0, labelsize=11)
    ax.tick_params(axis="y", labelsize=11)
    style_axes_frame(ax)

    all_vals = []
    for zone in ["up", "down"]:
        zone_sites = ws_sites_source[ws_sites_source["zone"] == zone]
        site_ids = zone_sites["sample_id"].astype(str).tolist()
        if not site_ids:
            continue
        subset = trend_df[trend_df["sample_id"].isin(site_ids)][
            ["sample_id", "sample_date", analyte]].copy()
        subset = subset.dropna(subset=[analyte, "sample_date"])
        subset = subset[subset[analyte] > 0]
        if subset.empty:
            continue
        subset["doy"] = subset["sample_date"].dt.dayofyear

        color = ZONE_COLORS[zone]
        ax.scatter(subset["doy"], subset[analyte],
                   marker=src_marker, facecolors="none", edgecolors=color,
                   linewidths=1.2, s=60, zorder=3)

        doys = subset["doy"].to_numpy(dtype=float)
        vals = subset[analyte].to_numpy(dtype=float)
        if len(doys) >= 2:
            slope, intercept = np.polyfit(doys, vals, 1)
            x_range = np.array([doys.min(), doys.max()])
            ax.plot(x_range, slope * x_range + intercept, color=color, linewidth=2.5,
                    zorder=4, label=ZONE_LABELS[zone])

        all_vals.extend(vals.tolist())

    if all_vals:
        ymax = np.nanpercentile(all_vals, 98) * 1.15
        ax.set_ylim(bottom=0, top=max(ymax, 0.01))

    handles = [
        Line2D([0], [0], marker=src_marker, linestyle="-", linewidth=2, markersize=8,
               markerfacecolor="none", markeredgecolor=ZONE_COLORS[z],
               markeredgewidth=1.2, color=ZONE_COLORS[z], label=ZONE_LABELS[z])
        for z in ["up", "down"]
    ]
    ax.legend(handles=handles, loc="upper right", frameon=False, fontsize=11)

    if not all_vals:
        ax.text(0.5, 0.5, "No data", transform=ax.transAxes,
                ha="center", va="center", fontsize=16, color="#888888")


def render_figure(ws_name, analyte, source, ws_polygon, ws_sites_source,
                  trend_df, hydro_gdf, lakes_gdf, bounds, out_path):
    """Render and save the paired watershed map and trend panel for one analyte and source."""
    site_ids = ws_sites_source["sample_id"].astype(str).tolist()
    valid_ids = set(
        trend_df.loc[
            trend_df["sample_id"].isin(site_ids) &
            trend_df[analyte].notna() &
            (trend_df[analyte] > 0),
            "sample_id",
        ].astype(str)
    )
    ws_sites_map = ws_sites_source[ws_sites_source["sample_id"].astype(str).isin(valid_ids)]

    fig, (ax_map, ax_ts) = plt.subplots(
        1, 2, figsize=(18, 10), gridspec_kw={"width_ratios": [1.05, 1.25]}
    )
    draw_map_panel(ax_map, ws_polygon, ws_sites_map, hydro_gdf, lakes_gdf, bounds)
    draw_trend_panel(ax_ts, trend_df, ws_sites_source, analyte, ws_name, source)
    fig.suptitle(f"{ws_name} | {analyte} | {SOURCE_LABELS.get(source, source)}", fontsize=18, y=0.98)
    fig.tight_layout(rect=[0, 0, 1, 0.965])
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def main():
    """Load Task 4 inputs, generate watershed figures, and export site zone labels."""
    plt.rcParams.update({
        "font.size": 13, "axes.titlesize": 16, "axes.labelsize": 13,
        "xtick.labelsize": 11, "ytick.labelsize": 11,
        "legend.fontsize": 10, "figure.titlesize": 18,
    })

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    print("Loading data...")
    trend_df, sites_gdf, watersheds_gdf, hydro_gdf, lakes_gdf = load_all_data()
    print(f"  {len(trend_df)} trend rows, {len(sites_gdf)} sites")

    all_labels = []
    generated  = 0

    for ws_name in WATERSHEDS:
        ws_polygon = watersheds_gdf[watersheds_gdf["name"] == ws_name].copy()
        if ws_polygon.empty:
            print(f"  WARNING: watershed '{ws_name}' not found")
            continue

        ws_sites = classify_sites(sites_gdf, ws_name, ws_polygon)
        bounds   = get_map_bounds(ws_polygon)
        up_n   = (ws_sites["zone"] == "up").sum()
        down_n = (ws_sites["zone"] == "down").sum()
        print(f"\n{ws_name}: {len(ws_sites)} sites  (upstream={up_n}, downstream={down_n})")

        all_labels.append(ws_sites[["sample_id", "zone"]].rename(columns={"zone": "group_label"}).copy())

        for analyte in ANALYTES:
            for source in SOURCES:
                ws_sites_src = ws_sites[ws_sites["source"] == source]
                fname    = f"{sanitize_filename(ws_name)}_{source}_{analyte}.png"
                out_path = OUT_DIR / fname
                render_figure(
                    ws_name=ws_name, analyte=analyte, source=source,
                    ws_polygon=ws_polygon, ws_sites_source=ws_sites_src,
                    trend_df=trend_df, hydro_gdf=hydro_gdf, lakes_gdf=lakes_gdf,
                    bounds=bounds, out_path=out_path,
                )
                up   = (ws_sites_src["zone"] == "up").sum()
                down = (ws_sites_src["zone"] == "down").sum()
                print(f"  {analyte}/{source}: up={up}, down={down} -> {fname}")
                generated += 1


    csv_df = pd.concat(all_labels, ignore_index=True).drop_duplicates("sample_id")
    csv_df["group_label"] = csv_df["group_label"].map({"up": "up", "down": "down"})
    csv_path = OUT_DIR / "site_zone_labels.csv"
    csv_df.to_csv(csv_path, index=False)
    print(f"\nCSV written: {csv_path}  ({len(csv_df)} sites)")
    print(f"Done. {generated} figures saved to {OUT_DIR}")


if __name__ == "__main__":
    main()
