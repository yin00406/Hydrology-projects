#!/usr/bin/env python3
"""Generate temporal median maps for selected analytes using shared mapping utilities."""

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
    summarize_analyte,
)

SCRIPT_DIR     = Path(__file__).resolve().parent
TREND_PATH     = SCRIPT_DIR / "DATA" / "trend_wqd_V4.csv"
META_PATH      = SCRIPT_DIR / "DATA" / "meta_trend_wqd_V3.csv"
SHAPEFILE_ROOT = SCRIPT_DIR / "DATA" / "shapefile"
OUT_DIR        = SCRIPT_DIR / "OUTPUT" / "Task 2_analyte"

ANALYTES = [
    "chloroph_ugl", "cl_mgl", "cond_uscm", "do_mgl", "no23_mgl",
    "ph_su", "secDepth_m", "so4_mgl", "temperature_d", "tp_mgl",
    "nh34_mgl", "no2_mgl", "no3_mgl", "na_mgl", "ca_mgl",
]
REVERSED_CMAP_ANALYTES = {"do_mgl", "secDepth_m"}

DATA_SOURCE_NOTE = {
    "rivers_streams": "Rivers/Streams: U.S. Census Bureau TIGER/Line LINEARWATER (2025)",
    "lakes":          "Lakes: U.S. Census Bureau TIGER/Line AREAWATER (2025)",
}


def main():
    """Load trend and spatial data, create analyte maps, and write a summary file."""
    ensure_dir(OUT_DIR)

    meta       = read_site_metadata(META_PATH)
    model_gdf, reservation_gdf, hydro_gdf, lakes_gdf, target_crs = read_spatial_layers(SHAPEFILE_ROOT)
    sites_gdf  = meta_to_projected_sites(meta, target_crs=target_crs)
    bounds     = get_bounds_with_padding(model_gdf, reservation_gdf, sites_gdf)

    header    = pd.read_csv(TREND_PATH, nrows=0).columns.tolist()
    available = [c for c in ANALYTES if c in header]
    trend     = pd.read_csv(TREND_PATH, usecols=["sample_id", *available])
    trend["sample_id"] = trend["sample_id"].astype(str)

    summary_lines = []
    for analyte in available:
        cmap       = MEDIAN_CMAP.reversed() if analyte in REVERSED_CMAP_ANALYTES else MEDIAN_CMAP
        summary_df = summarize_analyte(trend, analyte)
        out_path   = OUT_DIR / f"{sanitize_filename(analyte)}_temporal_median_map.png"
        plot_analyte_map(
            analyte=analyte,
            sites_gdf=sites_gdf,
            summary_df=summary_df,
            model_gdf=model_gdf,
            reservation_gdf=reservation_gdf,
            hydro_gdf=hydro_gdf,
            lakes_gdf=lakes_gdf,
            bounds=bounds,
            out_path=out_path,
            data_source_note=DATA_SOURCE_NOTE,
            cmap=cmap,
        )
        n_med = (summary_df["status"] == "median").sum()
        n_bdl = (summary_df["status"] == "bdl").sum()
        summary_lines.append(f"{analyte}: median_sites={n_med} | bdl_sites={n_bdl}")
        print(f"  {analyte} -> {out_path.name}")

    summary_path = OUT_DIR / "summary.txt"
    summary_path.write_text(
        "Task 1: Temporal median maps for 15 analytes\n"
        "BDL: values < 0 (zero is valid). Median: non-negative values only.\n"
        "Reversed colormap: do_mgl, secDepth_m.\n\n"
        + "\n".join(summary_lines)
    )
    print(f"\nDone. {len(available)} maps in {OUT_DIR}")


if __name__ == "__main__":
    main()
