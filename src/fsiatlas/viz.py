"""Publication-grade figures and interactive web data exports for FSIAtlas."""

from __future__ import annotations

import json
from typing import Any

import geopandas as gpd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
from matplotlib.patches import Patch
import numpy as np
import pandas as pd

from fsiatlas.config import (
    BUILDING_TYPES,
    FIG_DIR,
    OUT_DIR,
    PROC_DIR,
    UTM_MUMBAI,
    WEB_DATA_DIR,
    WGS84,
)

# Editorial warm-mineral palette (consistent across PNGs and web UI)
TYPE_COLORS = {
    "residential_formal": "#2B6CB0",       # slate blue
    "residential_informal": "#D97706",     # amber ochre
    "commercial_office_retail": "#DC2626", # crimson coral
    "industrial_warehouse": "#6B7280",     # steel gray
    "institutional_public": "#059669",     # emerald teal
}
TYPE_LABELS = {
    "residential_formal": "Residential (Formal)",
    "residential_informal": "Residential (Informal)",
    "commercial_office_retail": "Commercial / Office",
    "industrial_warehouse": "Industrial / Warehouse",
    "institutional_public": "Institutional / Public",
}

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "axes.titlesize": 12,
    "axes.titleweight": "bold",
    "axes.labelsize": 10,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.edgecolor": "#CBD5E1",
    "axes.linewidth": 0.9,
    "figure.facecolor": "#FAF9F6",
    "axes.facecolor": "#FFFFFF",
    "grid.color": "#E2E8F0",
    "grid.linewidth": 0.6,
})


def fig01_ms_coverage_audit() -> None:
    audit = json.loads((PROC_DIR / "ms_coverage_audit.json").read_text())
    wdf = pd.DataFrame(audit["by_ward"]).sort_values("ms_to_ghsl_coverage_ratio", ascending=True)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.0, 6.8), gridspec_kw={"width_ratios": [1.85, 1.05]})

    y = np.arange(len(wdf))
    labels = [f"{r['ward']} ({'IC' if r.get('is_island_city') else 'Sub'})" for _, r in wdf.iterrows()]
    ax1.barh(y, wdf["conflated_to_ghsl_coverage_ratio"] * 100.0, color="#CBD5E1", height=0.72, label="MS + OSM Gap-Fill")
    colors = ["#DC2626" if r == 0 else ("#D97706" if r < 0.45 else ("#2B6CB0" if r < 0.70 else "#059669")) for r in wdf["ms_to_ghsl_coverage_ratio"]]
    bars = ax1.barh(y, wdf["ms_to_ghsl_coverage_ratio"] * 100.0, color=colors, edgecolor="none", height=0.72, label="Microsoft Only")
    ax1.axvline(audit["city_ms_to_ghsl_ratio"] * 100.0, color="#0F172A", linestyle="--", linewidth=1.2,
                label=f"MS avg: {audit['city_ms_to_ghsl_ratio']*100:.1f}%")
    ax1.axvline(100.0, color="#94A3B8", linestyle=":", linewidth=1.0)
    ax1.set_yticks(y)
    ax1.set_yticklabels(labels, fontsize=8.5)
    ax1.set_xlabel("Footprint Area / GHSL E2025 Built-Up Surface (%)")
    ax1.set_title("A. All 24 BMC Wards: MS-Only Hole vs. OSM Gap-Fill")
    ax1.grid(axis="x", alpha=0.75)
    ax1.set_xlim(0, max(125, wdf["conflated_to_ghsl_coverage_ratio"].max() * 116))
    ax1.legend(loc="lower right", frameon=True, facecolor="white", fontsize=8.2)
    for yi, (_, row) in enumerate(wdf.iterrows()):
        mv = row["ms_to_ghsl_coverage_ratio"] * 100.0
        cv = row["conflated_to_ghsl_coverage_ratio"] * 100.0
        txt = f"MS: 0% → Conflated: {cv:.0f}%" if mv == 0 else f"{mv:.0f}% (→{cv:.0f}%)"
        ax1.text(max(mv, cv) + 1.5, yi, txt, va="center", fontsize=7.2, color="#991B1B" if mv == 0 else "#334155",
                 fontweight="bold" if mv == 0 else "normal")

    # Right panel: Slum vs Non-slum vs Citywide (Conflated)
    cats = ["Inside Slum\nClusters (MS)", "Non-Slum\nFormal (MS)", "Citywide\nMS Only", "Citywide\nMS + OSM"]
    ms_km2 = [audit["slum_ms_footprint_km2"], audit["nonslum_ms_footprint_km2"], audit["city_ms_footprint_km2"], audit["city_conflated_footprint_km2"]]
    gh_km2 = [audit["slum_ghsl_built_s_km2"], audit["nonslum_ghsl_built_s_km2"], audit["city_ghsl_built_s_km2"], audit["city_ghsl_built_s_km2"]]
    ratios = [
        audit["slum_ms_to_ghsl_ratio"] * 100.0,
        audit["nonslum_ms_to_ghsl_ratio"] * 100.0,
        audit["city_ms_to_ghsl_ratio"] * 100.0,
        audit["city_conflated_to_ghsl_ratio"] * 100.0,
    ]

    x = np.arange(len(cats))
    w = 0.36
    ax2.bar(x - w / 2, gh_km2, w, color="#CBD5E1", label="GHSL Built Surface (km²)")
    ax2.bar(x + w / 2, ms_km2, w, color=["#D97706", "#2B6CB0", "#0F172A", "#059669"], label="Footprints (km²)")
    for i, r in enumerate(ratios):
        top = max(gh_km2[i], ms_km2[i])
        ax2.text(x[i], top + 1.8, f"{r:.0f}%", ha="center", va="bottom", fontsize=9, fontweight="bold", color="#0F172A")
    ax2.set_xticks(x)
    ax2.set_xticklabels(cats, fontsize=8.3)
    ax2.set_ylabel("Total Built-Up Footprint Area (km²)")
    ax2.set_title("B. Slum Merging & Citywide Conflation")
    ax2.set_ylim(0, max(gh_km2) * 1.24)
    ax2.grid(axis="y", alpha=0.8)
    ax2.legend(loc="upper left", frameon=True, facecolor="white", fontsize=8.5)

    fig.suptitle(
        "Microsoft GlobalMLBuildingFootprints Coverage Audit — Greater Mumbai (2026-11-12 tile 123300311)\n"
        f"{audit['zero_ms_wards_count']} of 9 Island City wards have ZERO MS buildings  |  "
        f"Height tags: 0.0%  |  OSM height/levels recall: {audit['osm_recall_height_levels_pct']:.1f}%",
        fontsize=12.2, fontweight="bold", y=0.98,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.91])
    fig.savefig(FIG_DIR / "01_ms_coverage_audit.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


def fig02_model_validation() -> None:
    metrics = json.loads((OUT_DIR / "model_metrics.json").read_text())
    oof = pd.read_parquet(OUT_DIR / "floors_oof_validation.parquet")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.6, 5.8))

    # Left: Confusion matrix (row-normalized %) for best 5-class Spatial CV LightGBM
    best_t = metrics["typology"]["best_full_5class"]
    cm = np.asarray(best_t["confusion_matrix"], dtype=np.float64)
    cm_pct = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1.0) * 100.0
    short_lbls = ["Res.\nFormal", "Res.\nInformal", "Comm./\nOffice", "Ind./\nWhse", "Inst./\nPublic"]

    im = ax1.imshow(cm_pct, cmap="Blues", vmin=0, vmax=100)
    ax1.set_xticks(range(5))
    ax1.set_yticks(range(5))
    ax1.set_xticklabels(short_lbls, fontsize=9)
    ax1.set_yticklabels(short_lbls, fontsize=9)
    ax1.set_xlabel("Predicted Building Type")
    ax1.set_ylabel("Ground-Truth Label")
    ax1.set_title(
        f"A. Building Type Spatial CV (Macro-F1: {best_t['macro_f1']:.3f}, Acc: {best_t['accuracy']*100:.1f}%)"
    )
    for i in range(5):
        for j in range(5):
            val = cm_pct[i, j]
            cnt = int(cm[i, j])
            txt_col = "white" if val > 52 else "#0F172A"
            ax1.text(j, i, f"{val:.0f}%\n({cnt:,})", ha="center", va="center", fontsize=8, color=txt_col)

    # Right: Predicted vs Actual Floors (hexbin / log density + binned median)
    gt = oof["gt_floors"].to_numpy()
    pr = oof["pred_lgb_wt"].to_numpy()
    base = oof["pred_ghsl_base"].to_numpy()

    hb = ax2.hexbin(gt, pr, gridsize=38, xscale="log", yscale="log", mincnt=1, cmap="YlGnBu", bins="log")
    lims = [1, max(60, np.quantile(gt, 0.995))]
    ax2.plot(lims, lims, "r--", linewidth=1.3, label="1:1 Perfect")

    # Binned median curve
    bins = np.array([1, 2, 3, 4, 6, 8, 12, 18, 28, 45, 90])
    bx, by, bbase = [], [], []
    for k in range(len(bins) - 1):
        m = (gt >= bins[k]) & (gt < bins[k + 1])
        if m.sum() >= 15:
            bx.append(np.median(gt[m]))
            by.append(np.median(pr[m]))
            bbase.append(np.median(base[m]))
    ax2.plot(bx, by, "o-", color="#0F172A", linewidth=2.0, markersize=5, label="LightGBM (GHSL-wt) median")
    ax2.plot(bx, bbase, "s:", color="#D97706", linewidth=1.8, markersize=4.5, label="GHSL ANBH/3.2m baseline")

    lgb_m = next(x for x in metrics["floors"]["cv_models"] if x["model"] == "lightgbm_ghsl_weighted")
    base_m = next(x for x in metrics["floors"]["cv_models"] if x["model"] == "baseline_ghsl_anbh_div_3.2")
    ax2.set_xlabel("OSM Ground-Truth Floors (log scale)")
    ax2.set_ylabel("Out-of-Fold Predicted Floors (log scale)")
    ax2.set_title(
        f"B. Floor Count Spatial CV  (n={metrics['floors']['n_train']:,})\n"
        f"ML MAE={lgb_m['mae_floors']:.2f} vs GHSL MAE={base_m['mae_floors']:.2f}  |  "
        f"log-R²={lgb_m['log_r2_floors']:.3f}"
    )
    ax2.set_xlim(0.9, 75)
    ax2.set_ylim(0.9, 75)
    ax2.grid(True, which="both", alpha=0.35)
    ax2.legend(loc="upper left", frameon=True, facecolor="white", fontsize=8.5)
    cb = fig.colorbar(hb, ax=ax2, pad=0.02)
    cb.set_label("log₁₀(Buildings)")

    fig.suptitle(
        "5-Fold Spatial Block Cross-Validation (2 km × 2 km UTM Blocks, Zero Spatial Leakage)",
        fontsize=13, fontweight="bold", y=0.98,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.93])
    fig.savefig(FIG_DIR / "02_model_validation.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


def fig03_population_validation() -> None:
    wdf = pd.read_csv(OUT_DIR / "ward_summary.csv")
    oval = json.loads((OUT_DIR / "occupancy_validation.json").read_text())
    v_raw_c = next(x for x in oval["validations_24_wards"] if x["comparison"] == "conflated_raw_vs_census_2011")
    v_adj_c = next(x for x in oval["validations_24_wards"] if x["comparison"] == "cov_adj_vs_census_2011")
    v_adj_g = next(x for x in oval["validations_24_wards"] if x["comparison"] == "cov_adj_vs_ghsl_2025")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.4, 5.8))

    for ax, obs_col, obs_lbl, v_adj, title_tag in (
        (ax1, "census_2011_pop", "Census 2011 Ward Population (thousands)", v_adj_c, "A. vs. Census 2011"),
        (ax2, "ghsl_pop_2025", "GHSL E2025 Ward Population (thousands)", v_adj_g, "B. vs. GHSL E2025"),
    ):
        obs = wdf[obs_col].to_numpy() / 1e3
        raw = wdf["est_residents_raw"].to_numpy() / 1e3
        adj = wdf["est_residents_cov_adj"].to_numpy() / 1e3
        ic = wdf["is_island_city"].to_numpy(dtype=bool)

        lim = max(obs.max(), adj.max(), raw.max()) * 1.12
        ax.plot([0, lim], [0, lim], "--", color="#94A3B8", linewidth=1.2, label="1:1 Exact Match")
        ax.scatter(obs, raw, s=36, color="#CBD5E1", edgecolor="#64748B", linewidth=0.7, alpha=0.85,
                   label=f"Conflated raw (total {raw.sum()/1e3:.2f}M)")
        ax.scatter(obs[ic], adj[ic], s=62, color="#DC2626", edgecolor="white", linewidth=0.7, zorder=4, label="Island City (cov-adj)")
        ax.scatter(obs[~ic], adj[~ic], s=62, color="#2B6CB0", edgecolor="white", linewidth=0.7, zorder=4, label="Suburbs (cov-adj)")

        # Subtle connectors raw -> cov_adj
        for x, y0, y1 in zip(obs, raw, adj):
            ax.plot([x, x], [y0, y1], color="#CBD5E1", linewidth=0.7, zorder=1)

        # Label wards cleanly
        for w, x, y in zip(wdf["ward"], obs, adj):
            ax.annotate(w, (x, y), xytext=(4, 3), textcoords="offset points", fontsize=7.5, color="#1E293B")

        ax.set_xlim(0, lim)
        ax.set_ylim(0, lim)
        ax.set_xlabel(obs_lbl)
        ax.set_ylabel("Bottom-Up Estimated Residents (thousands)")
        ax.set_title(
            f"{title_tag}  |  r = {v_adj['pearson_r']:.3f}, ρ = {v_adj['spearman_rho']:.3f}\n"
            f"Cov-adj ratio = {v_adj['pred_to_obs_ratio']:.2f}×  |  MAPE = {v_adj['mape_pct']:.1f}%"
        )
        ax.grid(True, alpha=0.6)
        ax.legend(loc="upper left", frameon=True, facecolor="white", fontsize=8.2)

    ct = oval["city_totals"]
    fig.suptitle(
        "Independent 24-Ward Population Validation: Building Floor Area → Residents\n"
        f"Conflated Raw: {ct['est_residents_raw']/1e6:.2f}M  |  GHSL-Cov-Adjusted: {ct['est_residents_cov_adj']/1e6:.2f}M  |  "
        f"Census 2011: {ct['census_2011_pop']/1e6:.2f}M  |  GHSL E2025: {ct['ghsl_pop_2025']/1e6:.2f}M",
        fontsize=12.5, fontweight="bold", y=0.99,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.91])
    fig.savefig(FIG_DIR / "03_population_validation.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


def fig04_fsi_road_width_step() -> None:
    fsi = json.loads((OUT_DIR / "fsi_analysis.json").read_text())
    tdf = pd.DataFrame(fsi["by_zone_and_road_tier"])
    tiers = ["<9m", "9–12m", "12–18m", "18–27m", "≥27m"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.6, 5.8), sharey=True)
    for ax, zone in ((ax1, "Island City"), (ax2, "Suburbs")):
        sub = tdf[tdf["zone"] == zone].set_index("tier").reindex(tiers)
        x = np.arange(len(tiers))

        # Permissible step lines
        ax.step(x, sub["basic_fsi"], where="mid", color="#64748B", linestyle=":", linewidth=1.8, label="DCPR Basic FSI")
        ax.step(x, sub["max_table12_fsi"], where="mid", color="#DC2626", linestyle="-", linewidth=2.2, label="DCPR Table 12 Max (Base+Prem+TDR)")
        ax.step(x, sub["max_fungible_fsi"], where="mid", color="#991B1B", linestyle="--", linewidth=1.5, label="+35% Fungible Cap")

        # Realized parcel FSI IQR + median + P90
        p25 = sub["parcel_fsi_p25"].to_numpy(dtype=float)
        p75 = sub["parcel_fsi_p75"].to_numpy(dtype=float)
        med = sub["parcel_fsi_median"].to_numpy(dtype=float)
        p90 = sub["parcel_fsi_p90"].to_numpy(dtype=float)

        ax.bar(x, p75 - p25, bottom=p25, width=0.46, color="#2B6CB0", alpha=0.45, edgecolor="#1E40AF", linewidth=1.0, label="Realized FSI IQR (P25–P75)")
        ax.plot(x, med, "o-", color="#0F172A", linewidth=2.0, markersize=6, label="Realized Median FSI")
        ax.scatter(x, p90, marker="^", s=46, color="#D97706", zorder=5, label="Realized P90 FSI")

        # Annotate counts & % over cap
        for i, (_, row) in enumerate(sub.iterrows()):
            if pd.notna(row["n_buildings"]) and row["n_buildings"] > 0:
                ax.text(i, 0.14, f"n={int(row['n_buildings']):,}\n({row['pct_over_table12']:.0f}% >T12)",
                        ha="center", va="bottom", fontsize=7.5, color="#334155")

        corr_key = "parcel_island_city_vs_table12" if zone == "Island City" else "parcel_suburbs_vs_table12"
        cv = fsi["correlations"][corr_key]
        ax.set_xticks(x)
        ax.set_xticklabels(tiers)
        ax.set_xlabel("Nearest Abutting Road Width (m)")
        ax.set_title(f"{zone}  (Spearman ρ = {cv['spearman_rho']:.3f}, r = {cv['pearson_r']:.3f})")
        ax.grid(axis="y", alpha=0.6)
        ax.set_ylim(0, 6.2)

    ax1.set_ylabel("Floor Space Index (FSI)")
    ax1.legend(loc="upper left", frameon=True, facecolor="white", fontsize=8.0)

    c_all = fsi["correlations"]["parcel_all_vs_table12"]
    c_grid = fsi["correlations"]["grid_250m_all_vs_table12"]
    fig.suptitle(
        "Realized Building FSI vs. Mumbai DCPR 2034 Regulation 30(A) Table 12 Permissible FSI\n"
        f"Citywide correlation — Parcel proxy: ρ = {c_all['spearman_rho']:.3f}  |  250m grid net buildable: ρ = {c_grid['spearman_rho']:.3f}",
        fontsize=12.5, fontweight="bold", y=0.99,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.91])
    fig.savefig(FIG_DIR / "04_fsi_road_width_step.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


def fig05_mumbai_fsi_map() -> None:
    grid = pd.read_parquet(OUT_DIR / "grid_250m.parquet")
    wards = gpd.read_parquet(PROC_DIR / "bmc_wards.parquet")

    fig, axes = plt.subplots(1, 3, figsize=(16.5, 7.6))
    x = grid["gx"].to_numpy() + 125.0
    y = grid["gy"].to_numpy() + 125.0

    # Panel A: Built-Up Sq Footage Density (M sq ft per 250m cell)
    ax = axes[0]
    wards.plot(ax=ax, facecolor="#F1F5F9", edgecolor="#94A3B8", linewidth=0.5)
    vals_a = np.clip(grid["est_sqft"].to_numpy() / 1e6, 0.01, 6.0)
    sc_a = ax.scatter(x, y, c=vals_a, s=5.5, marker="s", cmap="magma_r", norm=mcolors.LogNorm(vmin=0.05, vmax=5.0), linewidths=0)
    cb_a = fig.colorbar(sc_a, ax=ax, shrink=0.72, pad=0.02)
    cb_a.set_label("Million sq ft / 250m cell (log)")
    ax.set_title("A. Estimated Built-Up Area Density")

    # Panel B: Dominant Building Type
    ax = axes[1]
    wards.plot(ax=ax, facecolor="#F1F5F9", edgecolor="#94A3B8", linewidth=0.5)
    tcols = [TYPE_COLORS.get(t, "#94A3B8") for t in grid["dom_type"]]
    ax.scatter(x, y, c=tcols, s=5.5, marker="s", linewidths=0)
    legend_handles = [Patch(facecolor=TYPE_COLORS[t], label=TYPE_LABELS[t]) for t in BUILDING_TYPES]
    ax.legend(handles=legend_handles, loc="upper left", fontsize=7.6, frameon=True, facecolor="white")
    ax.set_title("B. Dominant Building Typology")

    # Panel C: FSI Utilization Ratio (Realized Grid FSI / DCPR Table 12 Max)
    ax = axes[2]
    wards.plot(ax=ax, facecolor="#F1F5F9", edgecolor="#94A3B8", linewidth=0.5)
    util = np.clip(grid["utilization_t12"].to_numpy(), 0.0, 2.0)
    cmap_c = mcolors.TwoSlopeNorm(vmin=0.0, vcenter=1.0, vmax=2.0)
    sc_c = ax.scatter(x, y, c=util, s=5.5, marker="s", cmap="RdBu_r", norm=cmap_c, linewidths=0)
    cb_c = fig.colorbar(sc_c, ax=ax, shrink=0.72, pad=0.02)
    cb_c.set_label("Realized / Table 12 Max (>1 = Over-Cap)")
    ax.set_title("C. DCPR 2034 FSI Utilization Ratio")

    # Overlay key landmark ward labels on Panel A
    for _, row in wards.iterrows():
        if row["ward"] in {"A", "G/S", "H/E", "K/E", "L", "M/E", "P/N", "R/C", "S", "T"}:
            c = row.geometry.representative_point()
            ax0 = axes[0]
            ax0.text(c.x, c.y, row["ward"], fontsize=7, fontweight="bold", color="#0F172A",
                     ha="center", va="center", bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="none", alpha=0.65))

    for ax in axes:
        ax.set_aspect("equal")
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_xlabel("")
        ax.set_ylabel("")
        ax.spines["left"].set_visible(False)
        ax.spines["bottom"].set_visible(False)

    fig.suptitle(
        "Greater Mumbai Built-Form & DCPR 2034 FSI Atlas (250m × 250m Net-Buildable Grid, n="
        f"{len(grid):,} active cells)",
        fontsize=13.5, fontweight="bold", y=0.97,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.93])
    fig.savefig(FIG_DIR / "05_mumbai_fsi_map.png", dpi=190, bbox_inches="tight")
    plt.close(fig)


def fig06_ward_headroom_ranking() -> None:
    wdf = pd.read_csv(OUT_DIR / "ward_summary.csv").sort_values("parcel_fsi_median", ascending=True)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.8, 6.8), sharey=True)

    y = np.arange(len(wdf))
    labels = [f"{r['ward']} ({'IC' if r['is_island_city'] else 'Sub'})" for _, r in wdf.iterrows()]

    ax1.barh(y - 0.18, wdf["perm_fsi_t12_mean"], height=0.35, color="#CBD5E1", label="Mean DCPR Table 12 Max")
    cols_real = ["#DC2626" if ic else "#2B6CB0" for ic in wdf["is_island_city"]]
    ax1.barh(y + 0.18, wdf["parcel_fsi_median"], height=0.35, color=cols_real, label="Realized Median FSI (IC=Red, Sub=Blue)")
    ax1.set_yticks(y)
    ax1.set_yticklabels(labels, fontsize=8.5)
    ax1.set_xlabel("Floor Space Index (FSI)")
    ax1.set_title("A. Realized Median vs. Permissible FSI")
    ax1.grid(axis="x", alpha=0.6)
    ax1.legend(loc="lower right", frameon=True, facecolor="white", fontsize=8)

    # Panel B: Untapped sq ft headroom (million sq ft)
    bars = ax2.barh(y, wdf["headroom_t12_million_sqft"], height=0.62, color="#059669", alpha=0.85)
    ax2.set_xlabel("Untapped Permissible Headroom (Million sq ft, to Table 12 Max)")
    ax2.set_title("B. Estimated Undeveloped Sq Footage Headroom")
    ax2.grid(axis="x", alpha=0.6)
    for bar, val, ppl in zip(bars, wdf["headroom_t12_million_sqft"], wdf["headroom_extra_res_capacity"]):
        ax2.text(val + 1.5, bar.get_y() + bar.get_height() / 2,
                 f"{val:.0f}M sq ft (+{ppl/1e3:.0f}k ppl)", va="center", fontsize=7.3, color="#1E293B")
    ax2.set_xlim(0, wdf["headroom_t12_million_sqft"].max() * 1.38)

    fig.suptitle(
        "All 24 BMC Wards: Realized FSI vs. DCPR 2034 Table 12 Cap & Untapped Headroom",
        fontsize=13, fontweight="bold", y=0.98,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.93])
    fig.savefig(FIG_DIR / "06_ward_headroom_ranking.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


def export_web_data() -> None:
    grid = pd.read_parquet(OUT_DIR / "grid_250m.parquet")
    wdf = pd.read_csv(OUT_DIR / "ward_summary.csv")
    ingest = json.loads((PROC_DIR / "ingest_stats.json").read_text())
    audit = json.loads((PROC_DIR / "ms_coverage_audit.json").read_text())
    models = json.loads((OUT_DIR / "model_metrics.json").read_text())
    occ = json.loads((OUT_DIR / "occupancy_validation.json").read_text())
    fsi = json.loads((OUT_DIR / "fsi_analysis.json").read_text())

    # Compact grid array format for super-fast static Canvas rendering
    type_to_idx = {t: i for i, t in enumerate(BUILDING_TYPES)}
    # [lon, lat, est_sqft_k, dom_type_idx, est_people, realized_fsi_grid, perm_fsi_t12, util_t12, mean_floors, bldg_count, ward, slum_share, headroom_k_sqft]
    rows = []
    for r in grid.itertuples(index=False):
        rows.append([
            round(float(r.cx_lon), 5),
            round(float(r.cy_lat), 5),
            round(float(r.est_sqft) / 1e3, 1),
            int(type_to_idx.get(r.dom_type, 0)),
            round(float(r.est_people_supported), 0),
            round(float(r.realized_fsi_grid), 2),
            round(float(r.fsi_max_t12_mean), 2),
            round(float(r.utilization_t12), 2),
            round(float(r.mean_floors), 1),
            int(r.bldg_count),
            str(r.ward),
            round(float(r.slum_bldg_share), 2),
            round(float(r.headroom_t12_sqft) / 1e3, 1),
        ])

    grid_payload = {
        "cols": ["lon", "lat", "sqft_k", "type_idx", "people", "real_fsi", "perm_fsi", "util", "floors", "n", "ward", "slum", "headroom_k"],
        "types": BUILDING_TYPES,
        "type_labels": TYPE_LABELS,
        "type_colors": TYPE_COLORS,
        "bounds": {
            "min_lon": round(float(grid["cx_lon"].min()), 5),
            "max_lon": round(float(grid["cx_lon"].max()), 5),
            "min_lat": round(float(grid["cy_lat"].min()), 5),
            "max_lat": round(float(grid["cy_lat"].max()), 5),
        },
        "cells": rows,
    }
    (WEB_DATA_DIR / "mumbai_grid.json").write_text(json.dumps(grid_payload, separators=(",", ":")))

    summary_payload = {
        "generated_utc": ingest["generated_utc"],
        "microsoft": ingest["microsoft"],
        "coverage_audit": {k: v for k, v in audit.items() if k != "by_ward"},
        "models": {
            "spatial_cv_scheme": models["spatial_cv_scheme"],
            "typology_best_5class": {
                k: v for k, v in models["typology"]["best_full_5class"].items() if k != "confusion_matrix"
            },
            "typology_experiments": [
                {k: v for k, v in e.items() if k not in ("confusion_matrix", "per_class")}
                for e in models["typology"]["experiments"]
            ],
            "floors_n_train": models["floors"]["n_train"],
            "floors_cv": models["floors"]["cv_models"],
            "p10_p90_oof_coverage_pct": models["floors"]["p10_p90_oof_coverage_pct"],
            "volume_consistency": models["floors"]["volume_consistency"],
        },
        "occupancy": occ,
        "fsi": fsi,
        "wards": wdf.to_dict(orient="records"),
    }
    (WEB_DATA_DIR / "mumbai_summary.json").write_text(json.dumps(summary_payload, indent=2))
    print(f"  [web] exported mumbai_grid.json ({len(rows):,} cells) & mumbai_summary.json")


def build_all_viz() -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    WEB_DATA_DIR.mkdir(parents=True, exist_ok=True)
    print("=== Generating 6 Figures & Web Observatory JSON ===")
    fig01_ms_coverage_audit()
    fig02_model_validation()
    fig03_population_validation()
    fig04_fsi_road_width_step()
    fig05_mumbai_fsi_map()
    fig06_ward_headroom_ranking()
    export_web_data()
    print("  All 6 PNG figures saved to", FIG_DIR)


def main() -> None:
    build_all_viz()


if __name__ == "__main__":
    main()
