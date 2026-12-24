"""Mumbai DCPR 2034 FSI Rule Engine & Realized vs Permissible Correlation Analysis."""

from __future__ import annotations

import json
import time
from typing import Any

import geopandas as gpd
import numpy as np
import pandas as pd
from scipy.stats import kruskal, pearsonr, spearmanr
from shapely.geometry import box

from fsiatlas.config import (
    DCPR_FUNGIBLE_MULT,
    DCPR_ISLAND_CITY_TIERS,
    DCPR_SUBURB_TIERS,
    MUMBAI_RES_M2_PER_PERSON,
    OUT_DIR,
    PROC_DIR,
    SQM_TO_SQFT,
    UTM_MUMBAI,
    WGS84,
    dcpr_reg33_10_slum_fsi,
    dcpr_reg33_19_commercial_fsi,
    dcpr_table12_lookup,
)


def _apply_dcpr_rules(df: pd.DataFrame, road_col: str = "abutting_road_width_m") -> pd.DataFrame:
    """Assign DCPR 2034 Regulation 30(A) Table 12 + Fungible + Special Regime FSI to every building."""
    widths = df[road_col].to_numpy(dtype=np.float64)
    island = df["is_island_city"].to_numpy(dtype=bool)
    in_slum = df["in_slum_cluster"].to_numpy(dtype=bool)
    ptype = df["pred_type"].astype(str).to_numpy()
    lu = df["osm_landuse_cat"].astype(str).to_numpy()

    n = len(df)
    tier_lbl = np.empty(n, dtype=object)
    fsi_basic = np.empty(n, dtype=np.float32)
    fsi_max_t12 = np.empty(n, dtype=np.float32)
    fsi_max_fung = np.empty(n, dtype=np.float32)
    fsi_effective = np.empty(n, dtype=np.float32)
    regime = np.empty(n, dtype=object)
    excluded = np.zeros(n, dtype=bool)

    for i in range(n):
        t = dcpr_table12_lookup(widths[i], bool(island[i]))
        tier_lbl[i] = t.label
        fsi_basic[i] = t.basic
        fsi_max_t12[i] = t.max_table12
        fsi_max_fung[i] = t.max_table12 * DCPR_FUNGIBLE_MULT

        if lu[i] in ("airport_port", "water"):
            excluded[i] = True
            regime[i] = f"Excluded ({lu[i]})"
            fsi_effective[i] = t.max_table12
        elif lu[i] == "green_ndz":
            regime[i] = "NDZ / Green (restricted)"
            fsi_effective[i] = min(0.5, t.basic)
        elif in_slum[i]:
            regime[i] = "Reg 33(10) Slum Rehab"
            fsi_effective[i] = dcpr_reg33_10_slum_fsi(widths[i])
        elif ptype[i] == "commercial_office_retail" and widths[i] >= 12.0:
            reg_c = dcpr_reg33_19_commercial_fsi(widths[i])
            if reg_c is not None:
                regime[i] = "Reg 33(19) Commercial"
                fsi_effective[i] = reg_c
            else:
                regime[i] = "Reg 30(A) Table 12"
                fsi_effective[i] = t.max_table12
        else:
            regime[i] = "Reg 30(A) Table 12"
            fsi_effective[i] = t.max_table12

    return pd.DataFrame({
        "road_width_tier": tier_lbl,
        "fsi_basic": fsi_basic,
        "fsi_max_table12": fsi_max_t12,
        "fsi_max_with_fungible": fsi_max_fung,
        "fsi_effective_regime": fsi_effective,
        "dcpr_regime": regime,
        "fsi_excluded": excluded,
    })


def _safe_corr(x: np.ndarray, y: np.ndarray) -> dict[str, Any]:
    mask = np.isfinite(x) & np.isfinite(y)
    x, y = x[mask], y[mask]
    if len(x) < 10 or np.std(x) < 1e-9 or np.std(y) < 1e-9:
        return {"n": int(len(x)), "pearson_r": None, "spearman_rho": None}
    rp, pp = pearsonr(x, y)
    rs, ps = spearmanr(x, y)
    return {
        "n": int(len(x)),
        "pearson_r": round(float(rp), 4),
        "pearson_p": float(f"{pp:.2e}"),
        "spearman_rho": round(float(rs), 4),
        "spearman_p": float(f"{ps:.2e}"),
    }


def _build_grid_250m(
    df: pd.DataFrame,
    wards: gpd.GeoDataFrame,
    roads: gpd.GeoDataFrame,
    lu: gpd.GeoDataFrame,
    cell_m: float = 250.0,
) -> pd.DataFrame:
    """Aggregate buildings to 250m x 250m UTM grid cells with net buildable area FSI."""
    t0 = time.time()
    gx = (np.floor(df["x_utm"].to_numpy() / cell_m) * cell_m).astype(np.int64)
    gy = (np.floor(df["y_utm"].to_numpy() / cell_m) * cell_m).astype(np.int64)
    df = df.copy()
    df["gx"] = gx
    df["gy"] = gy
    df["cell_id"] = df["gx"].astype(str) + "_" + df["gy"].astype(str)

    # Aggregate building stats per grid cell
    agg = df.groupby("cell_id", sort=False).agg(
        gx=("gx", "first"),
        gy=("gy", "first"),
        ward=("ward", lambda s: s.mode().iloc[0]),
        is_island_city=("is_island_city", lambda s: bool(s.mean() >= 0.5)),
        bldg_count=("bldg_id", "count"),
        footprint_m2=("footprint_m2", "sum"),
        est_floor_area_m2=("est_floor_area_m2", "sum"),
        est_sqft=("est_sqft", "sum"),
        est_residents=("est_residents", "sum"),
        est_daytime_occ=("est_daytime_occ", "sum"),
        est_people_supported=("est_people_supported_total", "sum"),
        mean_floors=("pred_floors_p50", "mean"),
        max_floors=("pred_floors_p50", "max"),
        plot_proxy_sum_m2=("plot_area_proxy_m2", "sum"),
        mean_road_width_m=("abutting_road_width_m", "mean"),
        p75_road_width_m=("abutting_road_width_m", lambda s: float(np.quantile(s, 0.75))),
        max_road_width_50m=("max_road_width_50m", "mean"),
        fsi_basic_mean=("fsi_basic", "mean"),
        fsi_max_t12_mean=("fsi_max_table12", "mean"),
        fsi_max_fung_mean=("fsi_max_with_fungible", "mean"),
        fsi_eff_mean=("fsi_effective_regime", "mean"),
        slum_bldg_share=("in_slum_cluster", "mean"),
        near_transit_share=("dist_transit_m", lambda s: float((s <= 500.0).mean())),
        dom_type=("pred_type", lambda s: s.mode().iloc[0]),
        dom_regime=("dcpr_regime", lambda s: s.mode().iloc[0]),
        mean_ghsl_anbh=("ghsl_anbh", "mean"),
        mean_ghsl_pop=("ghsl_pop", "mean"),
        mean_lon=("lon", "mean"),
        mean_lat=("lat", "mean"),
    ).reset_index()

    # Compute net buildable area per cell (cell area minus non-buildable landuse & road buffers)
    cell_area_m2 = cell_m * cell_m
    cell_polys = [box(x, y, x + cell_m, y + cell_m) for x, y in zip(agg["gx"], agg["gy"])]
    cells_gdf = gpd.GeoDataFrame({"cell_id": agg["cell_id"].values}, geometry=cell_polys, crs=UTM_MUMBAI)

    # Land area inside BMC ward boundary
    ward_union = wards.geometry.union_all()
    land_area = cells_gdf.geometry.intersection(ward_union).area.to_numpy(dtype=np.float64)

    # Subtract road right-of-way area inside each cell (simplified fast length × width)
    road_j = gpd.sjoin(cells_gdf, roads[["width_m", "geometry"]], how="inner", predicate="intersects")
    road_area = np.zeros(len(agg), dtype=np.float64)
    if len(road_j) > 0:
        from shapely import intersection as shp_inter, length as shp_len
        cg = cells_gdf.geometry.to_numpy()[road_j.index.to_numpy()]
        rg = roads.geometry.to_numpy()[road_j["index_right"].to_numpy()]
        clipped_len = shp_len(shp_inter(cg, rg))
        ra = clipped_len * road_j["width_m"].to_numpy(dtype=np.float64)
        tmp_r = pd.DataFrame({"idx": road_j.index.to_numpy(), "ra": ra})
        rs = tmp_r.groupby("idx")["ra"].sum()
        road_area[rs.index.to_numpy()] = np.minimum(rs.to_numpy(), cell_area_m2 * 0.45)

    # Subtract airport/water/green_ndz landuse area (approx unioned per cell)
    nonb = lu[lu["landuse_cat"].isin(["airport_port", "water", "green_ndz"])].reset_index(drop=True)
    nonb_area = np.zeros(len(agg), dtype=np.float64)
    if len(nonb) > 0:
        nb_j = gpd.sjoin(cells_gdf, nonb[["geometry"]], how="inner", predicate="intersects")
        if len(nb_j) > 0:
            from shapely import area as shp_a, intersection as shp_inter
            cg = cells_gdf.geometry.to_numpy()[nb_j.index.to_numpy()]
            ng = nonb.geometry.to_numpy()[nb_j["index_right"].to_numpy()]
            ia = shp_a(shp_inter(cg, ng))
            tmp_n = pd.DataFrame({"idx": nb_j.index.to_numpy(), "ia": ia})
            ns = tmp_n.groupby("idx")["ia"].sum()
            nonb_area[ns.index.to_numpy()] = ns.to_numpy()

    # Ensure net buildable area is physically sensible (>= footprint area, <= land area)
    raw_net = land_area - road_area - nonb_area
    # Fall back to min(land_area - road_area, cell_area_m2) where OSM park overlaps residential edge
    fallback_net = np.maximum(land_area - road_area, agg["footprint_m2"].to_numpy(dtype=np.float64))
    net_buildable = np.where(raw_net >= agg["footprint_m2"].to_numpy(dtype=np.float64) * 0.8, raw_net, fallback_net)
    net_buildable = np.clip(net_buildable, np.maximum(agg["footprint_m2"].to_numpy(dtype=np.float64), 2500.0), cell_area_m2)

    agg["cell_area_m2"] = float(cell_area_m2)
    agg["land_area_m2"] = land_area.astype(np.float32)
    agg["road_area_m2"] = road_area.astype(np.float32)
    agg["nonbuildable_osm_m2"] = np.minimum(nonb_area, land_area).astype(np.float32)
    agg["net_buildable_area_m2"] = net_buildable.astype(np.float32)

    # Grid realized FSI (gross & net buildable)
    agg["gross_fsi_grid"] = (agg["est_floor_area_m2"] / cell_area_m2).astype(np.float32)
    agg["realized_fsi_grid"] = (agg["est_floor_area_m2"] / agg["net_buildable_area_m2"]).astype(np.float32)
    agg["utilization_t12"] = (agg["realized_fsi_grid"] / np.maximum(agg["fsi_max_t12_mean"], 0.1)).astype(np.float32)
    agg["utilization_fung"] = (agg["realized_fsi_grid"] / np.maximum(agg["fsi_max_fung_mean"], 0.1)).astype(np.float32)
    agg["headroom_t12_m2"] = np.maximum(
        0.0, agg["fsi_max_t12_mean"] * agg["net_buildable_area_m2"] - agg["est_floor_area_m2"]
    ).astype(np.float32)
    agg["headroom_t12_sqft"] = (agg["headroom_t12_m2"] * SQM_TO_SQFT).astype(np.float32)
    agg["over_t12_grid"] = agg["realized_fsi_grid"] > agg["fsi_max_t12_mean"]
    agg["over_fung_grid"] = agg["realized_fsi_grid"] > agg["fsi_max_fung_mean"]

    # Grid weighted area-based road width tier for clean summary tables
    agg["road_width_tier"] = [
        dcpr_table12_lookup(w, bool(ic)).label
        for w, ic in zip(agg["mean_road_width_m"], agg["is_island_city"])
    ]

    # Store lon/lat center for fast canvas map rendering
    from pyproj import Transformer
    tr = Transformer.from_crs(UTM_MUMBAI, WGS84, always_xy=True)
    clon, clat = tr.transform(agg["gx"].to_numpy() + cell_m / 2.0, agg["gy"].to_numpy() + cell_m / 2.0)
    agg["cx_lon"] = clon.astype(np.float32)
    agg["cy_lat"] = clat.astype(np.float32)

    print(f"  [grid] built {len(agg):,} active 250m cells in {time.time() - t0:.1f}s")
    return agg


def run_fsi_analysis() -> dict[str, Any]:
    t0 = time.time()
    print("=== Running Mumbai DCPR 2034 FSI Rule Engine & Correlation Analysis ===")
    df = pd.read_parquet(PROC_DIR / "mumbai_buildings_scored.parquet")
    wards = gpd.read_parquet(PROC_DIR / "bmc_wards.parquet")
    roads = gpd.read_parquet(PROC_DIR / "osm_roads.parquet")
    lu = gpd.read_parquet(PROC_DIR / "osm_landuse.parquet")

    # Apply DCPR rules (primary: nearest abutting road width)
    rules = _apply_dcpr_rules(df, road_col="abutting_road_width_m")
    df = pd.concat([df, rules], axis=1)

    # Sensitivity: max road width within 50m (corner/arterial plots)
    rules_50 = _apply_dcpr_rules(df, road_col="max_road_width_50m")
    df["fsi_max_table12_max50m"] = rules_50["fsi_max_table12"].to_numpy(dtype=np.float32)

    # Parcel-proxy realized FSI
    df["realized_fsi_parcel"] = (df["est_floor_area_m2"] / np.maximum(df["plot_area_proxy_m2"], 1.0)).astype(np.float32)
    df["fsi_utilization_parcel"] = (df["realized_fsi_parcel"] / np.maximum(df["fsi_max_table12"], 0.1)).astype(np.float32)
    df["headroom_parcel_m2"] = np.maximum(
        0.0, df["fsi_max_table12"] * df["plot_area_proxy_m2"] - df["est_floor_area_m2"]
    ).astype(np.float32)
    df["headroom_parcel_sqft"] = (df["headroom_parcel_m2"] * SQM_TO_SQFT).astype(np.float32)
    df["over_table12_parcel"] = df["realized_fsi_parcel"] > df["fsi_max_table12"]
    df["over_fungible_parcel"] = df["realized_fsi_parcel"] > df["fsi_max_with_fungible"]

    # Build 250m grid
    grid = _build_grid_250m(df, wards, roads, lu, cell_m=250.0)
    grid.to_parquet(OUT_DIR / "grid_250m.parquet", index=False)

    # Save scored buildings with FSI columns
    df.to_parquet(PROC_DIR / "mumbai_buildings_scored.parquet", index=False)

    # Filter out excluded airport/water & tiny edge parcels for clean correlation metrics
    valid_b = df[~df["fsi_excluded"] & (df["plot_area_proxy_m2"] >= 25.0)].copy()
    valid_b_ic = valid_b[valid_b["is_island_city"]]
    valid_b_sub = valid_b[~valid_b["is_island_city"]]
    valid_b_nonslum = valid_b[~valid_b["in_slum_cluster"]]

    valid_g = grid[grid["bldg_count"] >= 3].copy()
    valid_g_ic = valid_g[valid_g["is_island_city"]]
    valid_g_sub = valid_g[~valid_g["is_island_city"]]

    # Correlations
    correlations = {
        "parcel_all_vs_table12": _safe_corr(valid_b["fsi_max_table12"].to_numpy(), valid_b["realized_fsi_parcel"].to_numpy()),
        "parcel_all_vs_effective": _safe_corr(valid_b["fsi_effective_regime"].to_numpy(), valid_b["realized_fsi_parcel"].to_numpy()),
        "parcel_all_vs_table12_max50m_sens": _safe_corr(valid_b["fsi_max_table12_max50m"].to_numpy(), valid_b["realized_fsi_parcel"].to_numpy()),
        "parcel_island_city_vs_table12": _safe_corr(valid_b_ic["fsi_max_table12"].to_numpy(), valid_b_ic["realized_fsi_parcel"].to_numpy()),
        "parcel_suburbs_vs_table12": _safe_corr(valid_b_sub["fsi_max_table12"].to_numpy(), valid_b_sub["realized_fsi_parcel"].to_numpy()),
        "parcel_nonslum_vs_table12": _safe_corr(valid_b_nonslum["fsi_max_table12"].to_numpy(), valid_b_nonslum["realized_fsi_parcel"].to_numpy()),
        "parcel_road_width_vs_realized": _safe_corr(valid_b["abutting_road_width_m"].to_numpy(), valid_b["realized_fsi_parcel"].to_numpy()),
        "grid_250m_all_vs_table12": _safe_corr(valid_g["fsi_max_t12_mean"].to_numpy(), valid_g["realized_fsi_grid"].to_numpy()),
        "grid_250m_all_vs_effective": _safe_corr(valid_g["fsi_eff_mean"].to_numpy(), valid_g["realized_fsi_grid"].to_numpy()),
        "grid_250m_island_city_vs_table12": _safe_corr(valid_g_ic["fsi_max_t12_mean"].to_numpy(), valid_g_ic["realized_fsi_grid"].to_numpy()),
        "grid_250m_suburbs_vs_table12": _safe_corr(valid_g_sub["fsi_max_t12_mean"].to_numpy(), valid_g_sub["realized_fsi_grid"].to_numpy()),
        "grid_250m_road_width_vs_realized": _safe_corr(valid_g["mean_road_width_m"].to_numpy(), valid_g["realized_fsi_grid"].to_numpy()),
    }

    # Road-width tier breakdown (Island City vs Suburbs)
    tier_order = [t.label for t in DCPR_ISLAND_CITY_TIERS]
    tier_rows = []
    for zone_name, is_ic, tier_defs in (
        ("Island City", True, DCPR_ISLAND_CITY_TIERS),
        ("Suburbs", False, DCPR_SUBURB_TIERS),
    ):
        sub_z = valid_b[valid_b["is_island_city"] == is_ic]
        groups_kw = []
        for t in tier_defs:
            st = sub_z[sub_z["road_width_tier"] == t.label]
            vals = st["realized_fsi_parcel"].to_numpy(dtype=np.float64)
            if len(vals) >= 10:
                groups_kw.append(vals)
            # Also grid values in that tier
            stg = valid_g[(valid_g["is_island_city"] == is_ic) & (valid_g["road_width_tier"] == t.label)]
            tier_rows.append({
                "zone": zone_name,
                "tier": t.label,
                "basic_fsi": t.basic,
                "max_table12_fsi": t.max_table12,
                "max_fungible_fsi": round(t.max_table12 * DCPR_FUNGIBLE_MULT, 3),
                "n_buildings": int(len(st)),
                "n_grid_cells": int(len(stg)),
                "parcel_fsi_median": round(float(np.median(vals)), 3) if len(vals) else None,
                "parcel_fsi_mean": round(float(np.mean(vals)), 3) if len(vals) else None,
                "parcel_fsi_p25": round(float(np.quantile(vals, 0.25)), 3) if len(vals) else None,
                "parcel_fsi_p75": round(float(np.quantile(vals, 0.75)), 3) if len(vals) else None,
                "parcel_fsi_p90": round(float(np.quantile(vals, 0.90)), 3) if len(vals) else None,
                "grid_fsi_median": round(float(stg["realized_fsi_grid"].median()), 3) if len(stg) else None,
                "grid_fsi_p75": round(float(stg["realized_fsi_grid"].quantile(0.75)), 3) if len(stg) else None,
                "mean_floors": round(float(st["pred_floors_p50"].mean()), 2) if len(st) else None,
                "pct_over_table12": round(float((vals > t.max_table12).mean() * 100.0), 2) if len(vals) else None,
                "pct_over_fungible": round(float((vals > t.max_table12 * DCPR_FUNGIBLE_MULT).mean() * 100.0), 2) if len(vals) else None,
                "utilization_median": round(float(np.median(vals) / t.max_table12), 3) if len(vals) else None,
            })
        if len(groups_kw) >= 2:
            stat, pval = kruskal(*groups_kw)
            correlations[f"kruskal_{zone_name.lower().replace(' ', '_')}_tiers"] = {
                "H_stat": round(float(stat), 2),
                "p_value": float(f"{pval:.2e}"),
            }

    # Transit proximity comparison (<=500m vs >500m)
    near_tr = valid_b[valid_b["dist_transit_m"] <= 500.0]
    far_tr = valid_b[valid_b["dist_transit_m"] > 500.0]
    transit_comp = {
        "near_500m_n": int(len(near_tr)),
        "near_500m_median_fsi": round(float(near_tr["realized_fsi_parcel"].median()), 3),
        "near_500m_mean_fsi": round(float(near_tr["realized_fsi_parcel"].mean()), 3),
        "near_500m_mean_perm_t12": round(float(near_tr["fsi_max_table12"].mean()), 3),
        "near_500m_mean_floors": round(float(near_tr["pred_floors_p50"].mean()), 2),
        "far_500m_n": int(len(far_tr)),
        "far_500m_median_fsi": round(float(far_tr["realized_fsi_parcel"].median()), 3),
        "far_500m_mean_fsi": round(float(far_tr["realized_fsi_parcel"].mean()), 3),
        "far_500m_mean_perm_t12": round(float(far_tr["fsi_max_table12"].mean()), 3),
        "far_500m_mean_floors": round(float(far_tr["pred_floors_p50"].mean()), 2),
    }

    # Slum vs non-slum comparison
    sl_b = valid_b[valid_b["in_slum_cluster"]]
    ns_b = valid_b[~valid_b["in_slum_cluster"]]
    slum_comp = {
        "slum_n": int(len(sl_b)),
        "slum_median_fsi": round(float(sl_b["realized_fsi_parcel"].median()), 3) if len(sl_b) else None,
        "slum_mean_fsi": round(float(sl_b["realized_fsi_parcel"].mean()), 3) if len(sl_b) else None,
        "slum_mean_floors": round(float(sl_b["pred_floors_p50"].mean()), 2) if len(sl_b) else None,
        "nonslum_n": int(len(ns_b)),
        "nonslum_median_fsi": round(float(ns_b["realized_fsi_parcel"].median()), 3),
        "nonslum_mean_fsi": round(float(ns_b["realized_fsi_parcel"].mean()), 3),
        "nonslum_mean_floors": round(float(ns_b["pred_floors_p50"].mean()), 2),
    }

    # Update ward_summary.csv with FSI metrics & headroom
    wdf = pd.read_csv(OUT_DIR / "ward_summary.csv")
    ward_fsi_rows = []
    res_m2_formal = MUMBAI_RES_M2_PER_PERSON["base"]["formal"]
    for ward in wdf["ward"]:
        wb = valid_b[valid_b["ward"] == ward]
        wg = valid_g[valid_g["ward"] == ward]
        # Untapped residential/commercial headroom from parcel proxy
        headroom_m2 = float(wb["headroom_parcel_m2"].sum())
        headroom_res_m2 = float(wb.loc[wb["pred_type"] == "residential_formal", "headroom_parcel_m2"].sum())
        ward_fsi_rows.append({
            "ward": ward,
            "parcel_fsi_median": round(float(wb["realized_fsi_parcel"].median()), 3),
            "parcel_fsi_mean": round(float(wb["realized_fsi_parcel"].mean()), 3),
            "parcel_fsi_weighted": round(float(wb["est_floor_area_m2"].sum() / max(wb["plot_area_proxy_m2"].sum(), 1.0)), 3),
            "perm_fsi_t12_mean": round(float(wb["fsi_max_table12"].mean()), 3),
            "perm_fsi_fung_mean": round(float(wb["fsi_max_with_fungible"].mean()), 3),
            "grid_fsi_median": round(float(wg["realized_fsi_grid"].median()), 3) if len(wg) else 0.0,
            "grid_fsi_p90": round(float(wg["realized_fsi_grid"].quantile(0.90)), 3) if len(wg) else 0.0,
            "fsi_utilization_median": round(float(wb["fsi_utilization_parcel"].median()), 3),
            "pct_over_table12": round(float(wb["over_table12_parcel"].mean() * 100.0), 2),
            "pct_over_fungible": round(float(wb["over_fungible_parcel"].mean() * 100.0), 2),
            "headroom_t12_million_sqft": round(headroom_m2 * SQM_TO_SQFT / 1e6, 2),
            "headroom_extra_res_capacity": round(headroom_res_m2 / res_m2_formal, 0),
            "mean_floors": round(float(wb["pred_floors_p50"].mean()), 2),
        })
    wfdf = pd.DataFrame(ward_fsi_rows)
    wdf = wdf.merge(wfdf, on="ward", how="left")
    wdf.to_csv(OUT_DIR / "ward_summary.csv", index=False)

    # Top over-FSI 250m hotspots
    top_over = (
        valid_g.sort_values("realized_fsi_grid", ascending=False)
        .head(15)[["cell_id", "ward", "dom_type", "bldg_count", "mean_floors", "realized_fsi_grid", "fsi_max_t12_mean", "fsi_max_fung_mean", "utilization_t12", "est_sqft", "cx_lon", "cy_lat"]]
        .copy()
    )
    top_over_records = [
        {k: (round(float(v), 3) if isinstance(v, (float, np.floating)) else (int(v) if isinstance(v, (int, np.integer)) else v))
         for k, v in rec.items()}
        for rec in top_over.to_dict(orient="records")
    ]

    # Citywide totals
    tot_headroom_m2 = float(valid_b["headroom_parcel_m2"].sum())
    tot_headroom_res_m2 = float(valid_b.loc[valid_b["pred_type"] == "residential_formal", "headroom_parcel_m2"].sum())
    tot_over_t12_pct = float(valid_b["over_table12_parcel"].mean() * 100.0)
    tot_over_fung_pct = float(valid_b["over_fungible_parcel"].mean() * 100.0)

    # Road width source uncertainty audit
    rw_src = valid_b["road_width_source"].value_counts().to_dict()
    rw_src_pct = {k: round(100.0 * v / max(len(valid_b), 1), 2) for k, v in rw_src.items()}

    # Island City vs Suburbs + footprint source counts
    zone_counts = {
        "island_city_buildings": int(valid_b["is_island_city"].sum()),
        "suburbs_buildings": int((~valid_b["is_island_city"]).sum()),
        "footprint_source_counts": valid_b["footprint_source"].value_counts().to_dict() if "footprint_source" in valid_b.columns else {},
    }

    summary = {
        "elapsed_s": round(time.time() - t0, 1),
        "n_buildings_analyzed": int(len(valid_b)),
        "n_buildings_excluded": int(df["fsi_excluded"].sum()),
        "zone_and_source": zone_counts,
        "n_grid_cells_active": int(len(grid)),
        "n_grid_cells_ge3_bldgs": int(len(valid_g)),
        "city_fsi_summary": {
            "parcel_fsi_median": round(float(valid_b["realized_fsi_parcel"].median()), 3),
            "parcel_fsi_mean": round(float(valid_b["realized_fsi_parcel"].mean()), 3),
            "parcel_fsi_weighted": round(float(valid_b["est_floor_area_m2"].sum() / max(valid_b["plot_area_proxy_m2"].sum(), 1.0)), 3),
            "perm_table12_mean": round(float(valid_b["fsi_max_table12"].mean()), 3),
            "perm_fungible_mean": round(float(valid_b["fsi_max_with_fungible"].mean()), 3),
            "grid_250m_net_fsi_median": round(float(valid_g["realized_fsi_grid"].median()), 3),
            "grid_250m_net_fsi_p90": round(float(valid_g["realized_fsi_grid"].quantile(0.90)), 3),
            "grid_250m_gross_fsi_median": round(float(valid_g["gross_fsi_grid"].median()), 3),
            "parcel_utilization_median": round(float(valid_b["fsi_utilization_parcel"].median()), 3),
            "pct_buildings_over_table12": round(tot_over_t12_pct, 2),
            "pct_buildings_over_fungible": round(tot_over_fung_pct, 2),
            "pct_grid_over_table12": round(float(valid_g["over_t12_grid"].mean() * 100.0), 2),
            "pct_grid_over_fungible": round(float(valid_g["over_fung_grid"].mean() * 100.0), 2),
            "untapped_headroom_billion_sqft": round(tot_headroom_m2 * SQM_TO_SQFT / 1e9, 3),
            "untapped_res_extra_capacity": round(tot_headroom_res_m2 / res_m2_formal, 0),
        },
        "road_width_source_pct": rw_src_pct,
        "correlations": correlations,
        "by_zone_and_road_tier": tier_rows,
        "transit_comparison": transit_comp,
        "slum_vs_nonslum": slum_comp,
        "dcpr_regime_counts": df["dcpr_regime"].value_counts().to_dict(),
        "top_over_fsi_hotspots_250m": top_over_records,
    }
    out_path = OUT_DIR / "fsi_analysis.json"
    out_path.write_text(json.dumps(summary, indent=2))
    print("  City FSI Summary:", json.dumps(summary["city_fsi_summary"], indent=2))
    print("  Correlations:", {k: (v.get("spearman_rho"), v.get("pearson_r")) for k, v in correlations.items() if "kruskal" not in k})
    return summary


def main() -> None:
    run_fsi_analysis()


if __name__ == "__main__":
    main()
