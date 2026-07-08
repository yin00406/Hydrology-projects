#!/usr/bin/env python3
"""Generate temporal median maps for pesticide groups using shared mapping utilities."""

import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")

import pandas as pd

from map_utils import (
    MEDIAN_CMAP,
    ensure_dir,
    get_bounds_with_padding,
    meta_to_projected_sites,
    plot_analyte_map,
    read_site_metadata,
    read_spatial_layers,
    sanitize_filename,
    summarize_group,
)

SCRIPT_DIR     = Path(__file__).resolve().parent
TREND_PATH     = SCRIPT_DIR / "DATA" / "trend_wqd_V4.csv"
META_PATH      = SCRIPT_DIR / "DATA" / "meta_trend_wqd_V3.csv"
GROUP_PATH     = SCRIPT_DIR / "DATA" / "pesticide_group.csv"
SHAPEFILE_ROOT = SCRIPT_DIR / "DATA" / "shapefile"
OUT_DIR        = SCRIPT_DIR / "OUTPUT" / "Task 2_pesticide"

DATA_SOURCE_NOTE = {
    "rivers_streams": "Rivers/Streams: U.S. Census Bureau TIGER/Line LINEARWATER (2025)",
    "lakes":          "Lakes: U.S. Census Bureau TIGER/Line AREAWATER (2025)",
}


def load_group_mapping(group_path):
    """Load pesticide group names and measurement columns from the group CSV."""

    df = pd.read_csv(group_path, encoding="utf-8-sig")
    group_col = "group_6" if "group_6" in df.columns else "group"
    mapping = {}
    for _, row in df.iterrows():
        col   = str(row["col"]).strip()
        group = str(row[group_col]).strip()
        if not col or col == "nan" or not group or group == "nan":
            continue
        col_ugl = f"{col}_ugl" if not col.endswith("_ugl") else col
        mapping.setdefault(group, [])
        if col_ugl not in mapping[group]:
            mapping[group].append(col_ugl)
    return mapping


def main():
    """Load pesticide data, create group median maps, and write a summary file."""
    ensure_dir(OUT_DIR)

    group_mapping = load_group_mapping(GROUP_PATH)

    meta       = read_site_metadata(META_PATH)
    model_gdf, reservation_gdf, hydro_gdf, lakes_gdf, target_crs = read_spatial_layers(SHAPEFILE_ROOT)
    sites_gdf  = meta_to_projected_sites(meta, target_crs=target_crs)
    bounds     = get_bounds_with_padding(model_gdf, reservation_gdf, sites_gdf)

    header         = pd.read_csv(TREND_PATH, nrows=0).columns.tolist()
    all_pest_cols  = sorted({c for cols in group_mapping.values() for c in cols if c in header})
    trend          = pd.read_csv(TREND_PATH, usecols=["sample_id", *all_pest_cols])
    trend["sample_id"] = trend["sample_id"].astype(str)

    summary_lines = []
    for group_name, group_cols in group_mapping.items():
        available = [c for c in group_cols if c in trend.columns]
        if not available:
            summary_lines.append(f"{group_name}: skipped (no matching columns)")
            continue
        summary_df = summarize_group(trend, available)
        out_path   = OUT_DIR / f"{sanitize_filename(group_name)}_pesticide_group_map.png"
        plot_analyte_map(
            analyte=group_name,
            sites_gdf=sites_gdf,
            summary_df=summary_df,
            model_gdf=model_gdf,
            reservation_gdf=reservation_gdf,
            hydro_gdf=hydro_gdf,
            lakes_gdf=lakes_gdf,
            bounds=bounds,
            out_path=out_path,
            data_source_note=DATA_SOURCE_NOTE,
            cmap=MEDIAN_CMAP,
        )
        n_med = (summary_df["status"] == "median").sum()
        n_bdl = (summary_df["status"] == "bdl").sum()
        summary_lines.append(
            f"{group_name}: median_sites={n_med} | bdl_sites={n_bdl} | columns={len(available)}"
        )
        print(f"  {group_name} -> {out_path.name}")

    summary_path = OUT_DIR / "summary.txt"
    summary_path.write_text(
        "Task 2: Pesticide group temporal median maps\n"
        "Groups: group_6 column in pesticide_group.csv (6 groups).\n"
        "BDL: values < 0 (zero is valid). Median: non-negative pooled values only.\n\n"
        + "\n".join(summary_lines)
    )
    print(f"\nDone. {len(group_mapping)} group maps in {OUT_DIR}")


if __name__ == "__main__":
    main()
