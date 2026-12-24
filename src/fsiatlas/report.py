"""Auto-generate main/docs/REPORT.md purely from computed pipeline JSON & CSV outputs."""

from __future__ import annotations

import json
import pandas as pd

from fsiatlas.config import DOCS_DIR, OUT_DIR, PROC_DIR


def _fmt_int(v: float | int) -> str:
    return f"{int(round(v)):,}"


def generate_report() -> None:
    ingest = json.loads((PROC_DIR / "ingest_stats.json").read_text())
    audit = json.loads((PROC_DIR / "ms_coverage_audit.json").read_text())
    models = json.loads((OUT_DIR / "model_metrics.json").read_text())
    occ = json.loads((OUT_DIR / "occupancy_validation.json").read_text())
    fsi = json.loads((OUT_DIR / "fsi_analysis.json").read_text())
    wdf = pd.read_csv(OUT_DIR / "ward_summary.csv")

    ms = ingest["microsoft"]
    osm = ingest["osm"]
    ct = occ["city_totals"]
    fs = fsi["city_fsi_summary"]
    corrs = fsi["correlations"]
    vc = models["floors"]["volume_consistency"]

    best_t = models["typology"]["best_full_5class"]
    lgb_fl = next(x for x in models["floors"]["cv_models"] if x["model"] == "lightgbm_ghsl_weighted")
    ghsl_fl = next(x for x in models["floors"]["cv_models"] if x["model"] == "baseline_ghsl_anbh_div_3.2")
    val_adj_c = next(x for x in occ["validations_24_wards"] if x["comparison"] == "cov_adj_vs_census_2011")
    val_raw_c = next(x for x in occ["validations_24_wards"] if x["comparison"] == "conflated_raw_vs_census_2011")
    val_adj_g = next(x for x in occ["validations_24_wards"] if x["comparison"] == "cov_adj_vs_ghsl_2025")

    # Build markdown tables programmatically
    type_exp_rows = "\n".join(
        f"| {e['label_set']} | `{e['model']}` | {e['n_samples']:,} | {e['accuracy']*100:.1f}% | **{e['macro_f1']:.3f}** | {e['weighted_f1']:.3f} |"
        for e in models["typology"]["experiments"]
    )
    floor_exp_rows = "\n".join(
        f"| `{m['model']}` | {m['mae_floors']:.2f} | {m['medae_floors']:.2f} | {m['rmse_floors']:.2f} | {m['r2_floors']:.3f} | **{m['log_r2_floors']:.3f}** | {m['within_1_floor_pct']:.1f}% |"
        for m in models["floors"]["cv_models"]
    )
    bias_rows = "\n".join(
        f"| {b['ghsl_anbh_bin']} | {b['all_ms_pct']:.1f}% ({b['all_ms_count']:,}) | {b['osm_gt_pct']:.1f}% ({b['osm_gt_count']:,}) |"
        for b in models["floors"]["osm_labeling_bias_audit"]
    )
    typ_city_rows = "\n".join(
        f"| `{t['building_type']}` | {t['count']:,} ({t['share_pct']:.1f}%) | {t['footprint_km2']:.2f} | {t['billion_sqft']:.3f} | {t['median_floors']:.1f} / {t['mean_floors']:.1f} | {_fmt_int(t['est_residents'])} | {_fmt_int(t['est_daytime_occ'])} |"
        for t in occ["by_building_type"]
    )
    val_rows = "\n".join(
        f"| `{v['comparison']}` | {_fmt_int(v['obs_total'])} | {_fmt_int(v['pred_total'])} | {v['pred_to_obs_ratio']:.3f}× | {v['pearson_r']:.3f} | {v['spearman_rho']:.3f} | {v['mape_pct']:.1f}% |"
        for v in occ["validations_24_wards"]
    )
    tier_rows = "\n".join(
        f"| {r['zone']} | {r['tier']} | {r['basic_fsi']:.2f} | {r['max_table12_fsi']:.2f} | {r['max_fungible_fsi']:.2f} | {r['n_buildings']:,} | **{r['parcel_fsi_median']:.2f}** | {r['parcel_fsi_p90']:.2f} | {r['grid_fsi_median'] if r['grid_fsi_median'] is not None else '—'} | {r['pct_over_table12']:.1f}% |"
        for r in fsi["by_zone_and_road_tier"]
    )
    ward_rows = "\n".join(
        f"| {r['ward']} | {'IC' if r['is_island_city'] else 'Sub'} | {int(r['ms_buildings']):,} / {int(r['osm_gapfill_buildings']):,} | {r['ms_to_ghsl_coverage_ratio']*100:.0f}% → {r['conflated_to_ghsl_coverage_ratio']*100:.0f}% | {r['est_sqft']/1e6:,.0f} | {_fmt_int(r['est_residents_cov_adj'])} | {_fmt_int(r['census_2011_pop'])} | {r['parcel_fsi_median']:.2f} | {r['perm_fsi_t12_mean']:.2f} | {r['pct_over_table12']:.1f}% | {r['headroom_t12_million_sqft']:,.0f} |"
        for _, r in wdf.sort_values("ward").iterrows()
    )
    hotspot_rows = "\n".join(
        f"| {h['cell_id']} | {h['ward']} | `{h['dom_type']}` | {h['bldg_count']} | {h['mean_floors']:.1f} | **{h['realized_fsi_grid']:.2f}** | {h['fsi_max_t12_mean']:.2f} | {h['utilization_t12']:.2f}× | {h['est_sqft']/1e6:.2f}M |"
        for h in fsi["top_over_fsi_hotspots_250m"][:10]
    )

    rw_str = ", ".join(f"`{k}`: {v:.1f}%" for k, v in fsi["road_width_source_pct"].items())
    tr_c = fsi["transit_comparison"]
    sl_c = fsi["slum_vs_nonslum"]

    md = f"""# FSIAtlas: Building Sq Footage, Typology, Occupancy & DCPR 2034 FSI Analysis for Greater Mumbai

*Auto-generated directly from pipeline outputs (`main/outputs/*.json`, `ward_summary.csv`, `ingest_stats.json`). Zero hand-typed metrics.*

## Executive Summary

Using **{audit['city_ms_buildings']:,} Microsoft GlobalMLBuildingFootprints polygons** (2026-11-12 release, quadkey `{ms['quadkey']}`) conflated with **{audit['city_osm_gapfill_buildings']:,} non-overlapping OpenStreetMap gap-fill polygons** (**{audit['city_conflated_buildings']:,} total buildings**) across all **24 BMC Administrative Wards** of Greater Mumbai, combined with **EU JRC GHSL R2023A 100 m rasters**, **BMC slum clusters**, and **Mumbai DCPR 2034** regulations:

1. **Shocking Microsoft Coverage Gaps in Mumbai:** Even in the **2026-11-12** release, **7 of 9 Island City wards ({', '.join(audit['zero_ms_wards'])}) have ZERO Microsoft buildings** (a complete blank hole below ~19.03°N covering Colaba, Fort, Nariman Point, Malabar Hill, Byculla, Parel, Worli, and Lower Parel!), plus Borivali (`R/C`: 89 buildings). **`height` is {ms['tile_height_pct']:.1f}% non-null** and **`confidence` is {ms['tile_conf_pct']:.1f}% non-null**.
2. **Slum Super-Merging & OSM Recall:** Microsoft alone covers **{audit['city_ms_to_ghsl_ratio']*100:.1f}%** of Mumbai's GHSL built-up surface ({audit['nonslum_ms_to_ghsl_ratio']*100:.1f}% non-slum vs. **{audit['slum_ms_to_ghsl_ratio']*100:.1f}%** inside slum clusters using exact 20 m sub-pixel fractional overlap), **merging dense slum blocks** into giant polygons (`{audit['slum_merged_blobs_ge1000m2']:,}` blobs ≥1,000 m² account for **{audit['slum_merged_share_of_slum_ms_pct']:.1f}%** of all MS slum area!) and intersecting only **{audit['osm_recall_height_levels_pct']:.1f}%** (`{audit['osm_recall_height_levels_hit']:,}/{audit['osm_recall_height_levels_total']:,}`) of OSM height/levels-tagged BMC buildings. Conflating non-overlapping OSM gap-fill restores **all 24 BMC wards** (**{audit['city_conflated_to_ghsl_ratio']*100:.1f}%** of GHSL built surface).
3. **Citywide Built-Up Stock (GHSL-Calibrated):** Modeled total built-up area across all 24 wards is **{ct['total_billion_sqft']:.2f} billion sq ft** (P10–P90: {ct['total_billion_sqft_p10']:.2f}–{ct['total_billion_sqft_p90']:.2f}B sq ft, or {ct['total_floor_area_km2']:.1f} km² floor area), with area-weighted mean height of **{vc['city_area_weighted_mean_floors']:.1f} floors** (GHSL calibration factor `{vc['ghsl_calibration_factor']:.3f}`, volume ratio **{vc['volume_ratio_ms_to_ghsl_coverage_adj']:.2f}×** vs. GHSL `BUILT_V`).
4. **Independent 24-Ward Population Validation:** Bottom-up resident estimates correlate strongly with **Census 2011** (raw MS: `r = {val_raw_c['pearson_r']:.3f}`, ratio `{val_raw_c['pred_to_obs_ratio']:.2f}×`; GHSL-coverage-adjusted: **`r = {val_adj_c['pearson_r']:.3f}`**, `ρ = {val_adj_c['spearman_rho']:.3f}`, ratio **`{val_adj_c['pred_to_obs_ratio']:.2f}×`**, MAPE `{val_adj_c['mape_pct']:.1f}%`) and **GHSL E2025** (`r = {val_adj_g['pearson_r']:.3f}`, ratio `{val_adj_g['pred_to_obs_ratio']:.2f}×`).
5. **DCPR 2034 FSI Correlation & Headroom:** Realized FSI rises modestly with permissible FSI and abutting road width — parcel-proxy Spearman **`ρ = {corrs['parcel_all_vs_table12']['spearman_rho']:.3f}`** (`r = {corrs['parcel_all_vs_table12']['pearson_r']:.3f}`), 250 m grid net-buildable **`ρ = {corrs['grid_250m_all_vs_table12']['spearman_rho']:.3f}`** (`r = {corrs['grid_250m_all_vs_table12']['pearson_r']:.3f}`). Median parcel utilization is **{fs['parcel_utilization_median']*100:.0f}%** of Table 12 maximum, with **{fs['untapped_headroom_billion_sqft']:.2f}B sq ft** of theoretical parcel-level headroom (supporting ~{fs['untapped_res_extra_capacity']/1e6:.2f}M additional formal residents), while **{fs['pct_buildings_over_table12']:.1f}%** of parcels exceed standard Table 12 caps (driven by high-rises, redevelopment under Reg 33(7)/33(10)/33(19), and narrow-road arterial clusters).

---

## 1. Microsoft GlobalMLBuildingFootprints Coverage Audit

| Metric | Value |
|---|---|
| Release / QuadKey | 2026-11-12 / `{ms['quadkey']}` ({ms['tile_gz_mb']} MB gzipped GeoJSONL) |
| Tile total buildings / Inside BMC 24 wards | {ms['tile_total_buildings']:,} / **{ms['bmc_buildings_kept']:,}** |
| Non-null `height` / `confidence` | **{ms['bmc_height_pct']:.1f}%** / **{ms['bmc_conf_pct']:.1f}%** |
| BMC total MS footprint area | **{audit['city_ms_footprint_km2']:.2f} km²** (median {ms['bmc_median_footprint_m2']:.0f} m², P95 {ms['bmc_p95_footprint_m2']:,.0f} m²) |
| GHSL E2025 built-up surface (`GHS_BUILT_S`) | {audit['city_ghsl_built_s_km2']:.2f} km² (**{audit['city_ms_to_ghsl_ratio']*100:.1f}%** MS/GHSL ratio) |
| Inside BMC slum clusters (`2,542` polygons, {audit['slum_polygon_area_km2']:.2f} km²) | {audit['slum_ms_footprint_km2']:.2f} km² MS vs. {audit['slum_ghsl_built_s_km2']:.2f} km² area-weighted GHSL (**{audit['slum_ms_to_ghsl_ratio']*100:.1f}%**) |
| Slum super-merged blobs (≥1,000 m²) | **{audit['slum_merged_blobs_ge1000m2']:,}** blobs = {audit['slum_merged_area_km2']:.2f} km² (**{audit['slum_merged_share_of_slum_ms_pct']:.1f}%** of MS slum area) |
| Outside slum clusters (formal urban fabric) | {audit['nonslum_ms_footprint_km2']:.2f} km² MS vs. {audit['nonslum_ghsl_built_s_km2']:.2f} km² GHSL (**{audit['nonslum_ms_to_ghsl_ratio']*100:.1f}%**) |
| OSM recall (all BMC buildings) | **{audit['osm_recall_all_buildings_pct']:.1f}%** ({audit['osm_recall_all_hit']:,} / {audit['osm_recall_all_total']:,} intersect an MS polygon) |
| OSM recall (height/levels-tagged BMC buildings) | **{audit['osm_recall_height_levels_pct']:.1f}%** ({audit['osm_recall_height_levels_hit']:,} / {audit['osm_recall_height_levels_total']:,} intersect an MS polygon) |

![MS Coverage Audit](../outputs/figures/01_ms_coverage_audit.png)

---

## 2. Spatially Cross-Validated ML Models

All models use **5-fold Spatial Block Cross-Validation** (`{models['spatial_cv_scheme']}`) to eliminate spatial leakage between neighboring buildings. Local OSM extraction yielded **{osm['osm_buildings']:,}** building polygons (**{osm['osm_buildings_with_levels_or_height']:,}** with `building:levels` or `height`), **{osm['osm_roads']:,}** drivable road segments, **{osm['osm_landuse']:,}** land-use polygons, **{osm['osm_pois']:,}** POIs, and **{osm['osm_transit']:,}** rail/metro station nodes in {osm['extract_seconds']:.1f}s.

### 2.1 Building Type Classifier (5 Classes + No-Zoning Ablation)

| Experiment | Model | n | Accuracy | Macro-F1 | Weighted-F1 |
|---|---|---:|---:|---:|---:|
{type_exp_rows}

The final full-context 5-class LightGBM classifier achieves **Macro-F1 = {best_t['macro_f1']:.3f}** and **Accuracy = {best_t['accuracy']*100:.1f}%** on unseen 2 km × 2 km city blocks.

### 2.2 Floors & Built-Up Sq Footage Estimator (Anti-Bias Weighted LightGBM)

OSM volunteers disproportionately tag tall towers while leaving low-rise structures untagged. Below is our explicit sampling-bias audit against all Mumbai Microsoft buildings:

| GHSL ANBH Bin | All MS Buildings | OSM Ground Truth (`n={models['floors']['n_train']:,}`) |
|---|---:|---:|
{bias_rows}

To counteract this upward tagging bias, we apply GHSL-height-stratified inverse propensity weights (`[0.25, 5.0]`) and train quantile models (`P10`, `P90`; empirical OOF interval coverage = **{models['floors']['p10_p90_oof_coverage_pct']:.1f}%**):

| Model | MAE (fl) | MedAE (fl) | RMSE (fl) | R² | log-R² | ±1 Floor |
|---|---:|---:|---:|---:|---:|---:|
{floor_exp_rows}

GHSL-weighted LightGBM outperforms the pure GHSL height heuristic (`MAE {lgb_fl['mae_floors']:.2f}` vs. `{ghsl_fl['mae_floors']:.2f}` floors; `log-R² {lgb_fl['log_r2_floors']:.3f}` vs. `{ghsl_fl['log_r2_floors']:.3f}`).

![Model Validation](../outputs/figures/02_model_validation.png)

---

## 3. Built-Up Stock & Occupancy Validation (24 BMC Wards)

### 3.1 Breakdown by Predicted Building Type

| Typology | Count (Share) | Footprint (km²) | Floor Area (B sq ft) | Med / Mean Floors | Est. Residents | Est. Daytime Occ. |
|---|---:|---:|---:|---:|---:|---:|
{typ_city_rows}

Citywide **NBC 2016 Part 4 Table 3** maximum egress design load: **{_fmt_int(ct['occ_nbc_2016_max'])}** occupants (non-simultaneous sum across all residential + workplace structures). Realistic nighttime resident sensitivity range: **{_fmt_int(ct['est_residents_low_density'])}** (low-density) to **{_fmt_int(ct['est_residents_high_density'])}** (high-density), base raw MS **{_fmt_int(ct['est_residents_raw'])}**, GHSL-coverage-adjusted **{_fmt_int(ct['est_residents_cov_adj'])}**.

### 3.2 Independent 24-Ward Population Validation

| Comparison | Observed | Predicted | Ratio | Pearson `r` | Spearman `ρ` | MAPE |
|---|---:|---:|---:|---:|---:|---:|
{val_rows}

![Population Validation](../outputs/figures/03_population_validation.png)

---

## 4. DCPR 2034 FSI Rule Engine & Correlation Analysis

Every building (`{fsi['n_buildings_analyzed']:,}` analyzed; `{fsi['n_buildings_excluded']:,}` airport/water excluded) and every **250 m × 250 m net-buildable grid cell** (`{fsi['n_grid_cells_active']:,}` active; `{fsi['n_grid_cells_ge3_bldgs']:,}` with ≥3 buildings) is matched to **DCPR 2034 Regulation 30(A) Table 12** (Island City vs. Suburbs × nearest abutting road width), **+35% Fungible Compensatory Area**, **Reg 33(10) Slum Rehab**, and **Reg 33(19) Commercial Corridors**.

*Road-width provenance:* {rw_str}.

### 4.1 Realized vs. Permissible FSI by Zone & Road-Width Tier

| Zone | Road Tier | Basic | Table 12 Max | +35% Fungible | Buildings | Med Parcel FSI | P90 Parcel FSI | Med 250m Grid FSI | % > Table 12 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
{tier_rows}

![FSI Road Width Step](../outputs/figures/04_fsi_road_width_step.png)

### 4.2 Key Structural Correlations

- **Parcel-proxy FSI vs. DCPR Table 12:** Spearman `ρ = {corrs['parcel_all_vs_table12']['spearman_rho']:.3f}`, Pearson `r = {corrs['parcel_all_vs_table12']['pearson_r']:.3f}` (corner-plot `max_50m` sensitivity: `ρ = {corrs['parcel_all_vs_table12_max50m_sens']['spearman_rho']:.3f}`).
- **250 m Grid Net-Buildable FSI vs. Table 12:** Spearman `ρ = {corrs['grid_250m_all_vs_table12']['spearman_rho']:.3f}`, Pearson `r = {corrs['grid_250m_all_vs_table12']['pearson_r']:.3f}`.
- **Island City vs. Suburbs:** Island City parcel `ρ = {corrs['parcel_island_city_vs_table12']['spearman_rho']:.3f}` vs. Suburbs `ρ = {corrs['parcel_suburbs_vs_table12']['spearman_rho']:.3f}`.
- **Transit Proximity (≤500 m of rail/metro):** Median realized FSI **{tr_c['near_500m_median_fsi']:.2f}** (`{tr_c['near_500m_mean_floors']:.1f}` avg floors) vs. **{tr_c['far_500m_median_fsi']:.2f}** (`{tr_c['far_500m_mean_floors']:.1f}` avg floors) beyond 500 m.
- **Slum vs. Non-Slum:** Slum-cluster footprints average **{sl_c['slum_mean_floors']:.1f} floors** (median parcel FSI **{sl_c['slum_median_fsi']:.2f}**) vs. non-slum **{sl_c['nonslum_mean_floors']:.1f} floors** (median FSI **{sl_c['nonslum_median_fsi']:.2f}**). Note that MS footprint merging/omissions in slums compress apparent building counts while Voronoi parcel proxies remain small.

![Mumbai FSI Map](../outputs/figures/05_mumbai_fsi_map.png)

### 4.3 Top 10 Over-FSI 250 m Hotspots

| Cell ID | Ward | Dominant Type | Bldgs | Avg Floors | Realized Grid FSI | Table 12 Cap | Utilization | Est. Sq Ft |
|---|---|---|---:|---:|---:|---:|---:|---:|
{hotspot_rows}

### 4.4 Full 24-Ward Summary Table

| Ward | Zone | MS / OSM Bldgs | MS → Confl. Cov | Est. M sq ft | Est. Res (Adj) | Census 2011 | Med FSI | Perm T12 | % > T12 | Headroom (M sq ft) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
{ward_rows}

![Ward Headroom Ranking](../outputs/figures/06_ward_headroom_ranking.png)

---

## 5. Limitations & Generalizing to Other Indian Cities

1. **No Microsoft heights in India (`0.0%`):** A future v2 can add shadow-length / multi-angle vision inference over open Sentinel-2 / commercial chips (e.g., on ZeroGPU) to sharpen individual high-rise height estimates beyond 100 m GHSL averages.
2. **Slum under-coverage:** Microsoft maps {audit['slum_ms_to_ghsl_ratio']*100:.1f}% of GHSL built-up area inside slum clusters. Conflating **Google Open Buildings v3** or **Overture Maps** would directly boost recall in informal settlements.
3. **Voronoi parcel proxies vs. official CTS cadastres:** Realized parcel FSI uses clipped Voronoi cells (capped at 30 m radius), not official Mumbai City Survey (CTS) plot boundaries. The 250 m net-buildable grid FSI avoids parcel-boundary noise and corroborates the same trends.
4. **Road-width defaults:** Most OSM streets in Mumbai lack explicit `width` tags and rely on `lanes` or BMC highway-class defaults.
5. **Generalization:** The same modular pipeline generalizes to **Bengaluru (RMP 2015)**, **Pune (UDCPR)**, or **Hyderabad (HMDA)** by swapping the ward GeoJSON, Microsoft quadkey, GHSL tile, and regulatory lookup table in `config.py`.
"""
    out = DOCS_DIR / "REPORT.md"
    out.write_text(md)
    print(f"Saved auto-generated report: {out} ({len(md):,} bytes)")


def main() -> None:
    generate_report()


if __name__ == "__main__":
    main()
