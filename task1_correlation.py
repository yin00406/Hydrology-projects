"""Compute Spearman correlations between pesticide group detections and analytes and export matrices and heatmaps."""

from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats


SCRIPT_DIR      = Path(__file__).resolve().parent
PROJECT_ROOT    = SCRIPT_DIR.parent
TREND_PATH      = SCRIPT_DIR / "DATA" / "trend_wqd_V4.csv"
PEST_GROUP_PATH = SCRIPT_DIR / "DATA" / "pesticide_group.csv"
META_PATH       = SCRIPT_DIR / "DATA" / "meta_trend_wqd_V3.csv"

OUT_DIR = SCRIPT_DIR / "OUTPUT"
OUT_DIR.mkdir(parents=True, exist_ok=True)

MIN_N = 10


CATIONS = ["ca_mgl", "mg_mgl", "na_mgl", "k_mgl", "li_mgl", "sr_mgl",
           "al_mgl", "fe_mgl", "nh34_mgl"]
ANIONS  = ["cl_mgl", "so4_mgl", "no3_mgl", "no2_mgl", "no23_mgl",
           "br_mgl", "fl_mgl", "po4_mgl"]
OTHER   = ["18o_ppt", "2h_ppt", "chloroph_ugl", "cond_uscm", "do_mgl",
           "flow_cfs", "ph_su", "secDepth_m", "temperature_d",
           "p_mgl", "tp_mgl", "hardnessCaco3_mgl",
           "kjeldahlN_mgl", "totN_mgl", "tss_mgl"]
ANALYTE_COLS = CATIONS + ANIONS + OTHER


def load_pesticide_groups(path: Path) -> dict[str, list[str]]:
    """Load pesticide group definitions from a CSV into column-name lists."""

    df = pd.read_csv(path)
    df = df.dropna(subset=["col", "group"])
    groups: dict[str, list[str]] = {}
    for _, row in df.iterrows():
        g = row["group"].strip()
        col = f"{row['col']}_ugl"
        groups.setdefault(g, []).append(col)
    return groups


def encode_yn(series: pd.Series) -> pd.Series:
    """Convert pesticide measurements into detected, non-detected, or missing labels."""

    s = pd.to_numeric(series, errors="coerce")
    result = pd.Series(np.nan, index=series.index, dtype=object)
    result[s < 0]   = "N"
    result[s >= 0]  = "Y"
    return result


def merge_group_yn(df: pd.DataFrame, cols: list[str]) -> pd.Series:
    """Merge encoded pesticide member columns into one Y-priority group series."""

    present = [c for c in cols if c in df.columns]
    if not present:
        return pd.Series(np.nan, index=df.index, dtype=object)
    encoded = df[present].apply(encode_yn)
    has_y   = (encoded == "Y").any(axis=1)
    has_n   = (encoded == "N").any(axis=1)
    all_nan = encoded.isna().all(axis=1)
    result  = pd.Series(np.nan, index=df.index, dtype=object)
    result[has_n]   = "N"
    result[has_y]   = "Y"
    result[all_nan] = np.nan
    return result


def yn_to_numeric(series: pd.Series) -> pd.Series:
    """Convert Y/N pesticide labels to numeric values for rank correlation."""

    return series.map({"Y": 1, "N": 0})


def spearman_matrix(df: pd.DataFrame, rows: list[str], cols: list[str],
                    min_n: int = MIN_N) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Calculate pairwise Spearman rho, p-value, and sample-count matrices."""

    rho = pd.DataFrame(index=rows, columns=cols, dtype=float)
    pv  = pd.DataFrame(index=rows, columns=cols, dtype=float)
    nn  = pd.DataFrame(index=rows, columns=cols, dtype=float)
    for r in rows:
        for c in cols:
            x = pd.to_numeric(df[r], errors="coerce") if r in df.columns else pd.Series(dtype=float)
            y = pd.to_numeric(df[c], errors="coerce") if c in df.columns else pd.Series(dtype=float)
            pair = pd.concat([x, y], axis=1).dropna()
            n = len(pair)
            nn.loc[r, c] = n
            if n < min_n or pair.iloc[:, 0].nunique() < 2 or pair.iloc[:, 1].nunique() < 2:
                rho.loc[r, c] = np.nan
                pv.loc[r, c]  = np.nan
                continue
            res = stats.spearmanr(pair.iloc[:, 0], pair.iloc[:, 1])
            rho.loc[r, c] = res.statistic
            pv.loc[r, c]  = res.pvalue
    return rho, pv, nn


def draw_heatmap(rho: pd.DataFrame, pv: pd.DataFrame, nn: pd.DataFrame,
                 title: str, out_path: Path,
                 cell_size: float = 0.9) -> None:
    """Render a significance-colored Spearman heatmap with rho and sample-count labels."""

    pv_vals  = pv.astype(float).values
    data_raw = rho.astype(float).values
    nrows, ncols = data_raw.shape

    figsize = (cell_size * ncols + 6, cell_size * nrows + 4)
    fig, ax = plt.subplots(figsize=figsize)
    fig.patch.set_facecolor("white")
    ax.set_facecolor("white")


    sig_mask  = (pv_vals >= 0.05) | np.isnan(data_raw)
    data_plot = np.where(sig_mask, np.nan, data_raw)

    masked = np.ma.masked_invalid(data_plot)
    im = ax.imshow(masked, vmin=-1, vmax=1, cmap="RdBu_r", aspect="equal", alpha=0.6)

    ax.set_xticks(range(ncols))
    ax.set_xticklabels(rho.columns, rotation=45, ha="right", fontsize=16)
    ax.set_yticks(range(nrows))
    ax.set_yticklabels(rho.index, fontsize=16)

    ax.set_xticks(np.arange(ncols + 1) - 0.5, minor=True)
    ax.set_yticks(np.arange(nrows + 1) - 0.5, minor=True)
    ax.grid(which="minor", color="white", linewidth=0.8)
    ax.tick_params(which="minor", length=0)
    ax.tick_params(which="major", length=0)

    for i in range(nrows):
        for j in range(ncols):
            v     = data_raw[i, j]
            p     = pv_vals[i, j]
            n_val = nn.values[i, j]
            n     = int(n_val) if not np.isnan(n_val) else None
            n_str = f"n={n}" if n is not None else ""

            if np.isnan(v):
                continue

            is_sig = (not np.isnan(p)) and (p < 0.05)
            star   = "***" if p < 0.001 else "**" if p < 0.01 else "*" if p < 0.05 else ""

            if is_sig:
                ax.text(j, i - 0.28, f"ρ={v:.2f}", ha="center", va="center",
                        fontsize=12, color="black", fontweight="bold")
                if star:
                    ax.text(j, i + 0.02, star, ha="center", va="center",
                            fontsize=12, color="black")
                ax.text(j, i + 0.30, n_str, ha="center", va="center",
                        fontsize=12, color="black")
            else:
                ax.text(j, i - 0.18, f"ρ={v:.2f}", ha="center", va="center",
                        fontsize=12, color="black")
                ax.text(j, i + 0.22, n_str, ha="center", va="center",
                        fontsize=12, color="black")

    cbar = fig.colorbar(im, ax=ax, fraction=0.025, pad=0.02)
    cbar.set_label("Spearman ρ", fontsize=16)
    cbar.ax.tick_params(labelsize=14)
    ax.set_title(title, fontsize=18, pad=16)


    from matplotlib.patches import Patch
    from matplotlib.legend_handler import HandlerPatch
    import matplotlib.patches as mpatches

    class HandlerLabeledPatch(HandlerPatch):
        """Draw a legend patch with an optional centered letter."""

        def __init__(self, letter="", **kwargs):
            """Store the optional label letter before initializing the patch handler."""
            self.letter = letter
            super().__init__(**kwargs)

        def create_artists(self, legend, orig_handle, xdescent, ydescent,
                           width, height, fontsize, trans):
            """Create the legend patch artists and overlay the configured letter."""
            artists = super().create_artists(legend, orig_handle, xdescent,
                                             ydescent, width, height, fontsize, trans)
            if self.letter:
                cx = xdescent + width / 2
                cy = ydescent + height / 2
                txt = plt.Text(cx, cy, self.letter, ha="center", va="center",
                               fontsize=fontsize * 0.9, color="black",
                               transform=trans, fontweight="bold")
                artists.append(txt)
            return artists

    legend_elements = [
        Patch(facecolor="#6baed6", edgecolor="none", alpha=0.6,
              label="Colored cell: significant (p < 0.05)"),
        Patch(facecolor="white", edgecolor="none",
              label="Uncolored cell: not significant (p ≥ 0.05)"),
        Patch(facecolor="white", edgecolor="none",
              label="Blank cell: no sufficient pairwise observations"),
    ]
    handler_map = {
        legend_elements[0]: HandlerLabeledPatch(letter="A"),
        legend_elements[1]: HandlerLabeledPatch(letter="A"),
        legend_elements[2]: HandlerLabeledPatch(letter=""),
    }
    ax.legend(handles=legend_elements, handler_map=handler_map,
              loc="lower left", bbox_to_anchor=(0, -0.55), fontsize=16,
              frameon=False, borderpad=0.8, handlelength=1.5)

    fig.tight_layout(pad=4)
    fig.savefig(out_path, dpi=200, bbox_inches="tight", pad_inches=0.5)
    plt.close(fig)
    print(f"  Saved: {out_path.name}")


def run_subset(df: pd.DataFrame, group_col_names: list[str], analyte_cols: list[str],
               label: str, safe_label: str) -> None:
    """Compute and save Spearman outputs for one water-source subset."""

    print(f"\n── {label} (n_rows={len(df)}) ──")

    rho, pv, nn = spearman_matrix(df, group_col_names, analyte_cols)

    rho.to_csv(OUT_DIR / f"spearman_pestgroup_{safe_label}_rho.csv")
    pv .to_csv(OUT_DIR / f"spearman_pestgroup_{safe_label}_pvalue.csv")
    nn .to_csv(OUT_DIR / f"spearman_pestgroup_{safe_label}_n.csv")

    draw_heatmap(
        rho, pv, nn,
        title=(f"Spearman ρ: pesticide groups (Y/N ordinal) × analytes — {label}\n"
               f"min n={MIN_N} | * p<.05  ** p<.01  *** p<.001"),
        out_path=OUT_DIR / f"spearman_pestgroup_{safe_label}_heatmap.png",
    )


def main() -> None:
    """Load datasets, derive pesticide groups, and generate all correlation outputs."""

    trend = pd.read_csv(TREND_PATH)
    meta  = pd.read_csv(META_PATH)
    pest_groups = load_pesticide_groups(PEST_GROUP_PATH)

    print(f"Trend data: {trend.shape}")
    print(f"Pesticide groups ({len(pest_groups)}):")


    group_col_names: list[str] = []
    for group_name, members in pest_groups.items():
        trend[group_name] = yn_to_numeric(merge_group_yn(trend, members))
        group_col_names.append(group_name)
        present = [m for m in members if m in trend.columns]
        y_count = (trend[group_name] == 1).sum()
        n_count = (trend[group_name] == 0).sum()
        print(f"  [{group_name}]: {len(present)} member cols present, "
              f"Y={y_count}, N={n_count}, NaN={trend[group_name].isna().sum()}")


    analyte_cols = [c for c in ANALYTE_COLS if c in trend.columns]
    for c in analyte_cols:
        trend[c] = pd.to_numeric(trend[c], errors="coerce")


    meta["source_key"] = meta["source"].str.strip().str.lower().map(
        lambda v: {"groundwater": "groundwater", "lake": "lake"}.get(v, "streams")
    )
    trend = trend.merge(meta[["sample_id", "source_key"]], on="sample_id", how="left")
    print(f"\nWater source distribution:\n{trend['source_key'].value_counts(dropna=False).to_string()}")


    subsets = [
        (trend,                                        "All data",    "all"),
        (trend[trend["source_key"] == "groundwater"],  "Groundwater", "groundwater"),
        (trend[trend["source_key"] == "streams"],      "Streams",     "streams"),
        (trend[trend["source_key"] == "lake"],         "Lakes",       "lakes"),
    ]
    for df_sub, label, safe_label in subsets:
        run_subset(df_sub.copy(), group_col_names, analyte_cols, label, safe_label)

    print("\nDone. All outputs in:", OUT_DIR)
    for p in sorted(OUT_DIR.glob("spearman_pestgroup_*")):
        print(" -", p.name)


if __name__ == "__main__":
    main()
