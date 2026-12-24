"""Occupancy (people supported) modeling and 24-ward Census 2011 / GHSL E2025 validation."""

from __future__ import annotations

import json
import time
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr
from sklearn.metrics import r2_score

from fsiatlas.config import (
    BUILDING_TYPES,
    MUMBAI_DAYTIME_M2_PER_PERSON,
    MUMBAI_RES_M2_PER_PERSON,
    NBC_2016_M2_PER_PERSON,
    OUT_DIR,
    PROC_DIR,
    WARD_AREAS_DESC,
    WARD_CENSUS_2011,
)


def _compute_validation_metrics(obs: np.ndarray, pred: np.ndarray, label: str) -> dict[str, Any]:
    obs = np.asarray(obs, dtype=np.float64)
    pred = np.asarray(pred, dtype=np.float64)
    r_p, p_p = pearsonr(obs, pred)
    r_s, p_s = spearmanr(obs, pred)
    mape = float(np.mean(np.abs(pred - obs) / np.maximum(obs, 1.0)) * 100.0)
    ratio = float(pred.sum() / np.maximum(obs.sum(), 1.0))
    # Zero-intercept / raw R2 and linear-fit R2
    raw_r2 = float(r2_score(obs, pred))
    return {
        "comparison": label,
        "obs_total": round(float(obs.sum()), 0),
        "pred_total": round(float(pred.sum()), 0),
        "pred_to_obs_ratio": round(ratio, 3),
        "pearson_r": round(float(r_p), 4),
        "pearson_p": float(f"{p_p:.2e}"),
        "spearman_rho": round(float(r_s), 4),
        "spearman_p": float(f"{p_s:.2e}"),
        "r2_direct": round(raw_r2, 4),
        "r2_corr_sq": round(float(r_p ** 2), 4),
        "mape_pct": round(mape, 2),
    }


def compute_occupancy() -> dict[str, Any]:
    t0 = time.time()
    print("=== Computing Occupancy & 24-Ward Population Validation ===")
    df = pd.read_parquet(PROC_DIR / "mumbai_buildings_scored.parquet")
    audit = json.loads((PROC_DIR / "ms_coverage_audit.json").read_text())
    audit_by_ward = {r["ward"]: r for r in audit["by_ward"]}

    area = df["est_floor_area_m2"].to_numpy(dtype=np.float64)
    area_p10 = df["est_floor_area_m2_p10"].to_numpy(dtype=np.float64)
    area_p90 = df["est_floor_area_m2_p90"].to_numpy(dtype=np.float64)
    ptype = df["pred_type"].astype(str)

    # 1. NBC 2016 Part 4 Table 3 gross occupant load (code max design load)
    nbc_factor = ptype.map(NBC_2016_M2_PER_PERSON).fillna(12.5).to_numpy(dtype=np.float64)
    df["occ_nbc_2016_max"] = (area / nbc_factor).astype(np.float32)

    # 2. Nighttime resident capacity across 3 space-norm scenarios
    is_formal_res = (ptype == "residential_formal").to_numpy()
    is_inf_res = (ptype == "residential_informal").to_numpy()
    is_comm = (ptype == "commercial_office_retail").to_numpy()

    for scen, cfg in MUMBAI_RES_M2_PER_PERSON.items():
        res = np.zeros(len(df), dtype=np.float64)
        res[is_formal_res] = area[is_formal_res] / cfg["formal"]
        res[is_inf_res] = area[is_inf_res] / cfg["informal"]
        # Small residential component in mixed-use ground-floor-retail commercial blocks
        res[is_comm] = (area[is_comm] * cfg["commercial_mixed_share"]) / cfg["formal"]
        col = "est_residents" if scen == "base" else f"est_residents_{scen}"
        df[col] = res.astype(np.float32)

    # P10/P90 resident uncertainty under base norms
    cfg_b = MUMBAI_RES_M2_PER_PERSON["base"]
    res_p10 = np.zeros(len(df), dtype=np.float64)
    res_p90 = np.zeros(len(df), dtype=np.float64)
    res_p10[is_formal_res] = area_p10[is_formal_res] / cfg_b["formal"]
    res_p10[is_inf_res] = area_p10[is_inf_res] / cfg_b["informal"]
    res_p10[is_comm] = (area_p10[is_comm] * cfg_b["commercial_mixed_share"]) / cfg_b["formal"]
    res_p90[is_formal_res] = area_p90[is_formal_res] / cfg_b["formal"]
    res_p90[is_inf_res] = area_p90[is_inf_res] / cfg_b["informal"]
    res_p90[is_comm] = (area_p90[is_comm] * cfg_b["commercial_mixed_share"]) / cfg_b["formal"]
    df["est_residents_p10"] = res_p10.astype(np.float32)
    df["est_residents_p90"] = res_p90.astype(np.float32)

    # 3. Daytime working / visitor capacity (non-residential structures)
    day_occ = np.zeros(len(df), dtype=np.float64)
    for t_name, m2_pp in MUMBAI_DAYTIME_M2_PER_PERSON.items():
        mask = (ptype == t_name).to_numpy()
        day_occ[mask] = area[mask] / m2_pp
    df["est_daytime_occ"] = day_occ.astype(np.float32)

    # Total people supported (resident + daytime non-residential capacity)
    df["est_people_supported_total"] = (df["est_residents"] + df["est_daytime_occ"]).astype(np.float32)

    # 4. Ward aggregation & GHSL-coverage-adjusted resident estimate
    ward_rows = []
    for ward, g in df.groupby("ward", sort=True):
        wa = audit_by_ward[ward]
        ms_cov = float(wa["ms_to_ghsl_coverage_ratio"])
        conf_cov = float(wa.get("conflated_to_ghsl_coverage_ratio", ms_cov))
        # Clamp scaling factor to [1.0, 2.5] using conflated footprint coverage so blanks aren't exploded
        cov_scale = float(np.clip(1.0 / max(conf_cov, 0.35), 1.0, 2.5))
        res_raw = float(g["est_residents"].sum())
        res_adj = res_raw * cov_scale
        res_low = float(g["est_residents_low_density"].sum())
        res_high = float(g["est_residents_high_density"].sum())
        day_sum = float(g["est_daytime_occ"].sum())
        nbc_sum = float(g["occ_nbc_2016_max"].sum())
        census = float(WARD_CENSUS_2011.get(ward, 0))
        ghsl_pop = float(wa["ghsl_pop_2025"])
        ms_n = int((g["footprint_source"] == "microsoft").sum()) if "footprint_source" in g.columns else int(len(g))
        osm_n = int((g["footprint_source"] == "osm_gapfill").sum()) if "footprint_source" in g.columns else 0

        ward_rows.append({
            "ward": ward,
            "area_desc": WARD_AREAS_DESC.get(ward, ""),
            "is_island_city": bool(g["is_island_city"].iloc[0]),
            "ms_buildings": ms_n,
            "osm_gapfill_buildings": osm_n,
            "total_buildings": int(len(g)),
            "ms_footprint_m2": round(float(wa["ms_footprint_m2"]), 1),
            "conflated_footprint_m2": round(float(g["footprint_m2"].sum()), 1),
            "ghsl_built_s_m2": round(float(wa["ghsl_built_s_m2"]), 1),
            "ms_to_ghsl_coverage_ratio": round(ms_cov, 4),
            "conflated_to_ghsl_coverage_ratio": round(conf_cov, 4),
            "coverage_adj_scale": round(cov_scale, 3),
            "est_floor_area_m2": round(float(g["est_floor_area_m2"].sum()), 1),
            "est_sqft": round(float(g["est_sqft"].sum()), 0),
            "est_sqft_p10": round(float(g["est_sqft_p10"].sum()), 0),
            "est_sqft_p90": round(float(g["est_sqft_p90"].sum()), 0),
            "est_residents_raw": round(res_raw, 0),
            "est_residents_cov_adj": round(res_adj, 0),
            "est_residents_low_density": round(res_low, 0),
            "est_residents_high_density": round(res_high, 0),
            "est_daytime_occ": round(day_sum, 0),
            "occ_nbc_2016_max": round(nbc_sum, 0),
            "census_2011_pop": round(census, 0),
            "ghsl_pop_2025": round(ghsl_pop, 0),
            "res_raw_to_census_ratio": round(res_raw / max(census, 1.0), 3),
            "res_adj_to_census_ratio": round(res_adj / max(census, 1.0), 3),
            "res_raw_to_ghsl_ratio": round(res_raw / max(ghsl_pop, 1.0), 3),
            "res_adj_to_ghsl_ratio": round(res_adj / max(ghsl_pop, 1.0), 3),
        })

    wdf = pd.DataFrame(ward_rows).sort_values("ward").reset_index(drop=True)
    wdf.to_csv(OUT_DIR / "ward_summary.csv", index=False)

    # Validation metrics across all 24 wards
    validations = [
        _compute_validation_metrics(wdf["census_2011_pop"], wdf["est_residents_raw"], "conflated_raw_vs_census_2011"),
        _compute_validation_metrics(wdf["census_2011_pop"], wdf["est_residents_cov_adj"], "cov_adj_vs_census_2011"),
        _compute_validation_metrics(wdf["ghsl_pop_2025"], wdf["est_residents_raw"], "conflated_raw_vs_ghsl_2025"),
        _compute_validation_metrics(wdf["ghsl_pop_2025"], wdf["est_residents_cov_adj"], "cov_adj_vs_ghsl_2025"),
    ]

    # Breakdown by building type
    by_type = []
    for t in BUILDING_TYPES:
        sub = df[df["pred_type"] == t]
        by_type.append({
            "building_type": t,
            "count": int(len(sub)),
            "share_pct": round(100.0 * len(sub) / max(len(df), 1), 2),
            "footprint_km2": round(float(sub["footprint_m2"].sum() / 1e6), 3),
            "floor_area_km2": round(float(sub["est_floor_area_m2"].sum() / 1e6), 3),
            "billion_sqft": round(float(sub["est_sqft"].sum() / 1e9), 3),
            "mean_floors": round(float(sub["pred_floors_p50"].mean()), 2) if len(sub) else 0.0,
            "median_floors": round(float(sub["pred_floors_p50"].median()), 2) if len(sub) else 0.0,
            "est_residents": round(float(sub["est_residents"].sum()), 0),
            "est_daytime_occ": round(float(sub["est_daytime_occ"].sum()), 0),
            "occ_nbc_2016_max": round(float(sub["occ_nbc_2016_max"].sum()), 0),
        })

    # Save enriched buildings parquet
    out_scored = PROC_DIR / "mumbai_buildings_scored.parquet"
    df.to_parquet(out_scored, index=False)

    summary = {
        "elapsed_s": round(time.time() - t0, 1),
        "city_totals": {
            "total_buildings": int(len(df)),
            "total_footprint_km2": round(float(df["footprint_m2"].sum() / 1e6), 3),
            "total_floor_area_km2": round(float(df["est_floor_area_m2"].sum() / 1e6), 2),
            "total_billion_sqft": round(float(df["est_sqft"].sum() / 1e9), 3),
            "total_billion_sqft_p10": round(float(df["est_sqft_p10"].sum() / 1e9), 3),
            "total_billion_sqft_p90": round(float(df["est_sqft_p90"].sum() / 1e9), 3),
            "est_residents_raw": round(float(wdf["est_residents_raw"].sum()), 0),
            "est_residents_cov_adj": round(float(wdf["est_residents_cov_adj"].sum()), 0),
            "est_residents_low_density": round(float(wdf["est_residents_low_density"].sum()), 0),
            "est_residents_high_density": round(float(wdf["est_residents_high_density"].sum()), 0),
            "est_residents_p10": round(float(df["est_residents_p10"].sum()), 0),
            "est_residents_p90": round(float(df["est_residents_p90"].sum()), 0),
            "est_daytime_occ": round(float(wdf["est_daytime_occ"].sum()), 0),
            "occ_nbc_2016_max": round(float(wdf["occ_nbc_2016_max"].sum()), 0),
            "census_2011_pop": round(float(wdf["census_2011_pop"].sum()), 0),
            "ghsl_pop_2025": round(float(wdf["ghsl_pop_2025"].sum()), 0),
        },
        "space_norms_used": {
            "nbc_2016_m2_per_person": NBC_2016_M2_PER_PERSON,
            "mumbai_res_m2_per_person": MUMBAI_RES_M2_PER_PERSON,
            "mumbai_daytime_m2_per_person": MUMBAI_DAYTIME_M2_PER_PERSON,
        },
        "validations_24_wards": validations,
        "by_building_type": by_type,
    }
    out_val = OUT_DIR / "occupancy_validation.json"
    out_val.write_text(json.dumps(summary, indent=2))
    print("  City Totals:", json.dumps(summary["city_totals"], indent=2))
    for v in validations:
        print(f"  [val] {v['comparison']:26s} r={v['pearson_r']:.3f} rho={v['spearman_rho']:.3f} ratio={v['pred_to_obs_ratio']:.3f} MAPE={v['mape_pct']:.1f}%")
    return summary


def main() -> None:
    compute_occupancy()


if __name__ == "__main__":
    main()
