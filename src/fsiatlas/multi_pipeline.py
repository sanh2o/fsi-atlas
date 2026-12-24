"""Reusable fast pipeline for Pune, Bengaluru, Hyderabad, and Chennai (+ Mumbai sync).

Runs for each city:
1. Strict Microsoft-only coverage audit (per-ward MS/GHSL, zero-MS wards, merged blobs, OSM recall)
2. MS + non-overlapping OSM gap-fill conflation & full feature engineering (Voronoi proxy, KDTree, GHSL, roads, POIs, transit)
3. 5-fold Spatial Block CV (2 km × 2 km UTM blocks): 4-class building typology + GHSL-weighted floors + GHSL volume calibration
4. Occupancy modeling (NBC 2016 code-max + realistic gross residents + daytime) & ward-level GHSL E2025 validation
5. City-specific statutory FSI engine (UDCPR 2020, RMP 2015, GO 168 Uncapped Envelope, TNCDBR 2019) + 250 m net-buildable grid
6. Exports compact `grid_250m.json` + JSON/CSV summaries per city.
"""

from __future__ import annotations

import json
import math
import shutil
import time
from pathlib import Path
from typing import Any

import geopandas as gpd
import lightgbm as lgb
import numpy as np
import pandas as pd
import rasterio
from pyproj import Transformer
from rasterio.mask import mask as rio_mask
from scipy.spatial import cKDTree
from scipy.stats import pearsonr, spearmanr
from shapely import area as shp_area
from shapely import intersection as shp_intersection
from shapely import length as shp_length
from shapely.geometry import box
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from fsiatlas.cities import (
    CITIES,
    CITY_FSI_FUNCS,
    CITY_RES_M2_PER_PERSON,
    NEW_CITY_SLUGS,
    CitySpec,
)
from fsiatlas.config import (
    DATA_DIR,
    FLOOR_HEIGHT_M,
    MOLLWEIDE,
    MUMBAI_DAYTIME_M2_PER_PERSON,
    NBC_2016_M2_PER_PERSON,
    OUT_DIR,
    PROC_DIR,
    SQM_TO_SQFT,
    WEB_DATA_DIR,
    WGS84,
)
from fsiatlas.features import (
    _compute_morphology,
    _compute_neighborhood_context,
    _compute_poi_features,
    _compute_road_features,
    _compute_voronoi_plot_proxy,
)

OSM_CLASSES = [
    "residential_formal",
    "commercial_office_retail",
    "industrial_warehouse",
    "institutional_public",
]
ALL_5_CLASSES = [
    "residential_formal",
    "residential_informal",
    "commercial_office_retail",
    "industrial_warehouse",
    "institutional_public",
]

MORPH_COLS = [
    "footprint_m2", "log_footprint_m2", "perimeter_m", "compactness",
    "mrr_length_m", "mrr_width_m", "elongation", "rectangularity",
    "convexity", "vertex_count", "plot_area_proxy_m2", "ground_coverage",
]
CTX_COLS = [
    "nn1_dist_m", "nn3_mean_dist_m",
    "bldg_cnt_50m", "bldg_cov_50m",
    "bldg_cnt_150m", "bldg_cov_150m", "bldg_mean_area_150m", "bldg_std_area_150m",
    "bldg_cnt_300m", "bldg_cov_300m",
]
GHSL_COLS = [
    "ghsl_anbh", "ghsl_built_s", "ghsl_built_v", "ghsl_built_v_nres",
    "ghsl_pop", "ghsl_land", "ghsl_nres_share", "ghsl_implied_height_m",
    "ghsl_bldg_density_100m",
]
ROAD_COLS = [
    "nearest_road_dist_m", "abutting_road_width_m", "max_road_width_50m",
    "dist_transit_m", "dist_nearest_cbd_km",
]
POI_COLS = [
    "poi_retail_50m", "poi_retail_150m", "poi_office_50m", "poi_office_150m",
    "poi_institutional_50m", "poi_institutional_150m", "poi_industrial_50m", "poi_industrial_150m",
    "poi_hospitality_50m", "poi_hospitality_150m", "poi_total_150m",
]
NO_ZONING_NUM = MORPH_COLS + CTX_COLS + GHSL_COLS + ROAD_COLS
FULL_NUM = NO_ZONING_NUM + POI_COLS
CAT_ROAD = ["nearest_road_class"]
CAT_FULL = ["nearest_road_class", "osm_landuse_cat"]


def city_out_dir(slug: str) -> Path:
    d = OUT_DIR / "cities" / slug
    d.mkdir(parents=True, exist_ok=True)
    return d


def _sample_ghsl(gdir: Path, utm_epsg: str, xs: np.ndarray, ys: np.ndarray) -> pd.DataFrame:
    tr = Transformer.from_crs(utm_epsg, MOLLWEIDE, always_xy=True)
    mx, my = tr.transform(xs, ys)
    coords = list(zip(mx.tolist(), my.tolist()))
    cols: dict[str, np.ndarray] = {}
    for key in ("anbh", "built_s", "built_v", "built_v_nres", "pop", "land"):
        with rasterio.open(gdir / f"{key}.tif") as src:
            nd = src.nodata
            vals = np.fromiter((v[0] for v in src.sample(coords)), dtype=np.float32, count=len(coords))
            if nd is not None:
                vals = np.where(vals == nd, 0.0, vals)
            vals = np.where(np.isfinite(vals) & (vals > 0), vals, 0.0)
            cols[f"ghsl_{key}"] = vals
    df = pd.DataFrame(cols)
    df["ghsl_nres_share"] = np.clip(df["ghsl_built_v_nres"] / np.maximum(df["ghsl_built_v"], 1.0), 0.0, 1.0).astype(np.float32)
    df["ghsl_implied_height_m"] = np.clip(df["ghsl_built_v"] / np.maximum(df["ghsl_built_s"], 1.0), 0.0, 120.0).astype(np.float32)
    df["ghsl_bldg_density_100m"] = np.clip(df["ghsl_built_s"] / 10000.0, 0.0, 1.0).astype(np.float32)
    return df


def _safe_corr(x: np.ndarray, y: np.ndarray) -> dict[str, Any]:
    m = np.isfinite(x) & np.isfinite(y)
    x, y = x[m], y[m]
    if len(x) < 10 or np.std(x) < 1e-9 or np.std(y) < 1e-9:
        return {"n": int(len(x)), "pearson_r": None, "spearman_rho": None}
    rp, pp = pearsonr(x, y)
    rs, ps = spearmanr(x, y)
    return {"n": int(len(x)), "pearson_r": round(float(rp), 4), "pearson_p": float(f"{pp:.2e}"), "spearman_rho": round(float(rs), 4), "spearman_p": float(f"{ps:.2e}")}


def _spatial_blocks(df: pd.DataFrame, block_m: float = 2000.0) -> np.ndarray:
    bx = np.floor(df["x_utm"].to_numpy() / block_m).astype(np.int64)
    by = np.floor(df["y_utm"].to_numpy() / block_m).astype(np.int64)
    return bx * 100000 + by


def _sum_raster_poly(path: Path, geom) -> float:
    with rasterio.open(path) as src:
        try:
            out, _ = rio_mask(src, [geom], crop=True, filled=True, nodata=0.0)
        except ValueError:
            return 0.0
        arr = out[0].astype(np.float64)
        return float(np.sum(arr[np.isfinite(arr) & (arr > 0)]))


def sync_mumbai_to_cities() -> None:
    """Copy Mumbai's already-verified outputs into outputs/cities/mumbai/ without re-running."""
    dst = city_out_dir("mumbai")
    audit = json.loads((PROC_DIR / "ms_coverage_audit.json").read_text())
    ingest = json.loads((PROC_DIR / "ingest_stats.json").read_text())
    models = json.loads((OUT_DIR / "model_metrics.json").read_text())
    occ = json.loads((OUT_DIR / "occupancy_validation.json").read_text())
    fsi = json.loads((OUT_DIR / "fsi_analysis.json").read_text())
    shutil.copy2(PROC_DIR / "ingest_stats.json", dst / "ingest_stats.json")
    shutil.copy2(PROC_DIR / "ms_coverage_audit.json", dst / "ms_coverage_audit.json")
    shutil.copy2(OUT_DIR / "model_metrics.json", dst / "model_metrics.json")
    shutil.copy2(OUT_DIR / "occupancy_validation.json", dst / "occupancy_validation.json")
    shutil.copy2(OUT_DIR / "fsi_analysis.json", dst / "fsi_analysis.json")
    shutil.copy2(OUT_DIR / "ward_summary.csv", dst / "ward_summary.csv")
    shutil.copy2(WEB_DATA_DIR / "mumbai_grid.json", dst / "grid_250m.json")
    # Also write normalized city_summary.json
    (dst / "city_summary.json").write_text(json.dumps({
        "slug": "mumbai",
        "display_name": CITIES["mumbai"].display_name,
        "state": CITIES["mumbai"].state,
        "authority": CITIES["mumbai"].authority,
        "fsi_regime_name": CITIES["mumbai"].fsi_regime_name,
        "fsi_regime_short": CITIES["mumbai"].fsi_regime_short,
        "is_uncapped": False,
        "microsoft": ingest["microsoft"],
        "coverage_audit": {k: v for k, v in audit.items() if k != "by_ward"},
        "models": models,
        "occupancy": occ,
        "fsi": fsi,
        "wards_count": 24,
    }, indent=2))
    print("[sync] copied Mumbai outputs -> outputs/cities/mumbai/")


def run_city(slug: str) -> dict[str, Any]:
    spec = CITIES[slug]
    t0 = time.time()
    cdir = DATA_DIR / "cities" / slug
    odir = city_out_dir(slug)
    gdir = cdir / "ghsl"
    print(f"\n================ {spec.display_name.upper()} ({spec.fsi_regime_short}) ================")

    ms_raw = gpd.read_parquet(cdir / "ms_buildings.parquet").reset_index(drop=True)
    wards = gpd.read_parquet(cdir / "wards.parquet").reset_index(drop=True)
    osm_bldgs = gpd.read_parquet(cdir / "osm_buildings.parquet")
    osm_roads = gpd.read_parquet(cdir / "osm_roads.parquet")
    osm_lu = gpd.read_parquet(cdir / "osm_landuse.parquet")
    osm_pois = gpd.read_parquet(cdir / "osm_pois.parquet")
    osm_transit = gpd.read_parquet(cdir / "osm_transit.parquet")
    ingest_stats = json.loads((cdir / "ingest_stats.json").read_text())

    # 1. Conflation: MS + non-overlapping inside-city OSM gap-fill
    tc = time.time()
    city_union = wards.geometry.union_all()
    osm_in = osm_bldgs.copy()
    osm_in["osm_area_m2"] = osm_in.geometry.area
    osm_in = osm_in[(osm_in["osm_area_m2"] >= 5.0) & osm_in.geometry.centroid.within(city_union)].reset_index(drop=True)
    ov = gpd.sjoin(osm_in[["osm_id", "osm_area_m2", "geometry"]], ms_raw[["bldg_id", "geometry"]], how="inner", predicate="intersects")
    ov_frac = np.zeros(len(osm_in), dtype=np.float32)
    if len(ov) > 0:
        og = osm_in.geometry.to_numpy()[ov.index.to_numpy()]
        mg = ms_raw.geometry.to_numpy()[ov["index_right"].to_numpy()]
        ia = shp_area(shp_intersection(og, mg))
        ia_sum = pd.DataFrame({"idx": ov.index.to_numpy(), "ia": ia}).groupby("idx")["ia"].sum()
        ix = ia_sum.index.to_numpy()
        ov_frac[ix] = ia_sum.to_numpy() / np.maximum(osm_in["osm_area_m2"].to_numpy()[ix], 1.0)
    osm_gap = osm_in[ov_frac < 0.20].reset_index(drop=True)

    ms_part = gpd.GeoDataFrame({"footprint_source": ["microsoft"] * len(ms_raw)}, geometry=ms_raw.geometry.values, crs=spec.utm_epsg)
    osm_part = gpd.GeoDataFrame({"footprint_source": ["osm_gapfill"] * len(osm_gap)}, geometry=osm_gap.geometry.values, crs=spec.utm_epsg)
    bldg = gpd.GeoDataFrame(pd.concat([ms_part, osm_part], ignore_index=True), geometry="geometry", crs=spec.utm_epsg)
    bldg["bldg_id"] = np.arange(len(bldg), dtype=np.int32)
    print(f"  [conflate] MS={len(ms_raw):,} + OSM gap={len(osm_gap):,} -> {len(bldg):,} ({time.time()-tc:.1f}s)")

    geoms = bldg.geometry.to_numpy()
    centroids = bldg.geometry.centroid
    xs = centroids.x.to_numpy(dtype=np.float64)
    ys = centroids.y.to_numpy(dtype=np.float64)

    # 2. Features
    morph = _compute_morphology(geoms)
    ctx = _compute_neighborhood_context(xs, ys, morph["footprint_m2"].to_numpy())
    plot_area_proxy = _compute_voronoi_plot_proxy(xs, ys, geoms, morph["footprint_m2"].to_numpy(), max_radius_m=30.0)
    ground_cov = np.clip(morph["footprint_m2"].to_numpy() / np.maximum(plot_area_proxy, 1.0), 0.01, 1.0).astype(np.float32)
    ghsl = _sample_ghsl(gdir, spec.utm_epsg, xs, ys)

    pts_gdf = gpd.GeoDataFrame({"bldg_id": bldg["bldg_id"].values}, geometry=centroids, crs=spec.utm_epsg)
    wj = gpd.sjoin(pts_gdf, wards[["ward", "geometry"]], how="left", predicate="intersects")
    wj = wj.drop_duplicates("bldg_id", keep="first").set_index("bldg_id").reindex(bldg["bldg_id"].values)
    miss = wj["ward"].isna()
    if miss.any():
        m_ids = bldg.loc[miss.values, "bldg_id"].values
        wn = gpd.sjoin_nearest(pts_gdf[pts_gdf["bldg_id"].isin(m_ids)], wards[["ward", "geometry"]], how="left")
        wn = wn.drop_duplicates("bldg_id", keep="first").set_index("bldg_id")
        wj.loc[m_ids, "ward"] = wn["ward"]

    # Landuse
    lu_prio = {"airport_port": 7, "industrial": 6, "commercial": 5, "institutional": 4, "green_ndz": 3, "water": 2, "residential": 1}
    osm_lu = osm_lu.copy()
    osm_lu["prio"] = osm_lu["landuse_cat"].map(lu_prio).fillna(0)
    lj = gpd.sjoin(pts_gdf, osm_lu[["landuse_cat", "prio", "geometry"]], how="left", predicate="intersects")
    lj = lj.sort_values(["bldg_id", "prio"], ascending=[True, False]).drop_duplicates("bldg_id", keep="first")
    lj = lj.set_index("bldg_id").reindex(bldg["bldg_id"].values)
    lu_cat = lj["landuse_cat"].fillna("unknown").astype(str).to_numpy()

    # Roads, POIs, Transit, CBD
    roads_df = _compute_road_features(bldg.assign(bldg_id=bldg["bldg_id"].values), osm_roads)
    poi_df = _compute_poi_features(xs, ys, osm_pois)
    if len(osm_transit) > 0:
        tr_tree = cKDTree(np.column_stack([osm_transit.geometry.x.to_numpy(), osm_transit.geometry.y.to_numpy()]))
        dist_tr, _ = tr_tree.query(np.column_stack([xs, ys]), k=1, workers=4)
    else:
        dist_tr = np.full(len(bldg), 9999.0, dtype=np.float32)

    tf_wu = Transformer.from_crs(WGS84, spec.utm_epsg, always_xy=True)
    d_cbd = np.full(len(bldg), 1e9, dtype=np.float64)
    for _, (la, lo) in spec.cbds.items():
        cx, cy = tf_wu.transform(lo, la)
        d_cbd = np.minimum(d_cbd, np.hypot(xs - cx, ys - cy) / 1000.0)

    # OSM GT matching
    osm_lbl = osm_in[osm_in["levels"].notna() | osm_in["height_m"].notna() | osm_in["osm_type_cat"].notna()].reset_index(drop=True)
    jg = gpd.sjoin(bldg[["bldg_id", "geometry"]].assign(fp=morph["footprint_m2"].to_numpy()),
                   osm_lbl[["osm_type_cat", "levels", "height_m", "osm_area_m2", "geometry"]], how="inner", predicate="intersects")
    n = len(bldg)
    gt_floors = np.full(n, np.nan, dtype=np.float32)
    gt_type = np.full(n, None, dtype=object)
    if len(jg) > 0:
        mg = geoms[jg["bldg_id"].to_numpy()]
        og = osm_lbl.geometry.to_numpy()[jg["index_right"].to_numpy()]
        ia = shp_area(shp_intersection(mg, og))
        ua = np.maximum(jg["fp"].to_numpy() + jg["osm_area_m2"].to_numpy() - ia, 1.0)
        ma = np.maximum(np.minimum(jg["fp"].to_numpy(), jg["osm_area_m2"].to_numpy()), 1.0)
        jg = jg.copy()
        jg["iou"] = ia / ua
        jg["ov"] = ia / ma
        jg = jg[(jg["ov"] >= 0.30) | (jg["iou"] >= 0.25)].copy()
        jg["score"] = jg["iou"] + 0.15 * jg["levels"].notna().astype(float) + 0.10 * jg["osm_type_cat"].notna().astype(float)
        best = jg.sort_values(["bldg_id", "score"], ascending=[True, False]).drop_duplicates("bldg_id", keep="first")
        ids = best["bldg_id"].to_numpy()
        lv = best["levels"].to_numpy(dtype=np.float64)
        ht = best["height_m"].to_numpy(dtype=np.float64)
        tp = best["osm_type_cat"].to_numpy()
        for k, bid in enumerate(ids):
            if np.isfinite(lv[k]) and 1.0 <= lv[k] <= 90.0:
                gt_floors[bid] = float(lv[k])
            elif np.isfinite(ht[k]) and ht[k] >= 2.0:
                gt_floors[bid] = float(np.clip(round(ht[k] / 3.2), 1.0, 90.0))
            if pd.notna(tp[k]):
                gt_type[bid] = str(tp[k])

    tr_back = Transformer.from_crs(spec.utm_epsg, WGS84, always_xy=True)
    lons, lats = tr_back.transform(xs, ys)

    df = pd.concat([
        pd.DataFrame({
            "bldg_id": bldg["bldg_id"].to_numpy(dtype=np.int32),
            "footprint_source": bldg["footprint_source"].astype(str).to_numpy(),
            "x_utm": xs.astype(np.float32),
            "y_utm": ys.astype(np.float32),
            "lon": lons.astype(np.float32),
            "lat": lats.astype(np.float32),
            "ward": wj["ward"].astype(str).to_numpy(),
            "plot_area_proxy_m2": plot_area_proxy,
            "ground_coverage": ground_cov,
            "osm_landuse_cat": lu_cat,
            "dist_transit_m": dist_tr.astype(np.float32),
            "dist_nearest_cbd_km": d_cbd.astype(np.float32),
            "gt_floors": gt_floors,
            "gt_type": gt_type,
        }),
        morph, ctx, ghsl, roads_df, poi_df,
    ], axis=1)

    # 3. Strict Microsoft-only coverage audit across all wards
    wards_moll = wards.to_crs(MOLLWEIDE)
    bs_path = gdir / "built_s.tif"
    bv_path = gdir / "built_v.tif"
    pop_path = gdir / "pop.tif"
    ms_only = df[df["footprint_source"] == "microsoft"]
    w_audit_rows = []
    # Fast raster zonal stats via center-pixel join
    with rasterio.open(bs_path) as s_bs, rasterio.open(bv_path) as s_bv, rasterio.open(pop_path) as s_po:
        a_bs = np.where(np.isfinite(s_bs.read(1)), np.maximum(s_bs.read(1), 0.0), 0.0)
        a_bv = np.where(np.isfinite(s_bv.read(1)), np.maximum(s_bv.read(1), 0.0), 0.0)
        a_po = np.where(np.isfinite(s_po.read(1)), np.maximum(s_po.read(1), 0.0), 0.0)
        tf_m = s_bs.transform
        # Vectorized pixel centroids inside city bbox
        rr, cc = np.where((a_bs > 0) | (a_po > 0))
        px_x = tf_m.c + (cc + 0.5) * tf_m.a
        px_y = tf_m.f + (rr + 0.5) * tf_m.e
        px_gdf = gpd.GeoDataFrame(
            {"bs": a_bs[rr, cc], "bv": a_bv[rr, cc], "po": a_po[rr, cc]},
            geometry=gpd.points_from_xy(px_x, px_y), crs=MOLLWEIDE,
        )
        pz = gpd.sjoin(px_gdf, wards_moll[["ward", "geometry"]], how="inner", predicate="intersects")
        pz_agg = pz.groupby("ward")[["bs", "bv", "po"]].sum().reindex(wards["ward"], fill_value=0.0)

    ms_w = ms_only.groupby("ward")["footprint_m2"].agg(["count", "sum"]).reindex(wards["ward"], fill_value=0.0)
    cf_w = df.groupby("ward")["footprint_m2"].agg(["count", "sum"]).reindex(wards["ward"], fill_value=0.0)
    for w in wards["ward"]:
        gb = float(pz_agg.loc[w, "bs"])
        gv = float(pz_agg.loc[w, "bv"])
        gp = float(pz_agg.loc[w, "po"])
        ma = float(ms_w.loc[w, "sum"])
        ca = float(cf_w.loc[w, "sum"])
        w_audit_rows.append({
            "ward": w,
            "ms_buildings": int(ms_w.loc[w, "count"]),
            "conflated_buildings": int(cf_w.loc[w, "count"]),
            "osm_gapfill_buildings": int(cf_w.loc[w, "count"] - ms_w.loc[w, "count"]),
            "ms_footprint_m2": round(ma, 1),
            "conflated_footprint_m2": round(ca, 1),
            "ghsl_built_s_m2": round(gb, 1),
            "ghsl_built_v_m3": round(gv, 1),
            "ghsl_pop_2025": round(gp, 1),
            "ms_to_ghsl_coverage_ratio": round(ma / max(gb, 1.0), 4),
            "conflated_to_ghsl_coverage_ratio": round(ca / max(gb, 1.0), 4),
        })

    # OSM recall of MS
    osm_lh = osm_in[osm_in["levels"].notna() | osm_in["height_m"].notna()].reset_index(drop=True)
    jlh = gpd.sjoin(osm_lh[["osm_id", "geometry"]], ms_raw[["bldg_id", "geometry"]], how="inner", predicate="intersects")
    osm_lh_hit = int(jlh["osm_id"].nunique())
    jall = gpd.sjoin(osm_in[["osm_id", "geometry"]], ms_raw[["bldg_id", "geometry"]], how="inner", predicate="intersects")
    osm_all_hit = int(jall["osm_id"].nunique())

    tot_ms_a = float(ms_only["footprint_m2"].sum())
    tot_cf_a = float(df["footprint_m2"].sum())
    tot_gh_s = sum(r["ghsl_built_s_m2"] for r in w_audit_rows)
    tot_gh_v = sum(r["ghsl_built_v_m3"] for r in w_audit_rows)
    zero_w = [r["ward"] for r in w_audit_rows if r["ms_buildings"] == 0]
    merged_ge1000 = int((ms_only["footprint_m2"] >= 1000.0).sum())
    audit = {
        "city_ms_buildings": int(len(ms_only)),
        "city_osm_gapfill_buildings": int(len(osm_gap)),
        "city_conflated_buildings": int(len(df)),
        "city_ms_footprint_km2": round(tot_ms_a / 1e6, 3),
        "city_conflated_footprint_km2": round(tot_cf_a / 1e6, 3),
        "city_ghsl_built_s_km2": round(tot_gh_s / 1e6, 3),
        "city_ghsl_built_v_million_m3": round(tot_gh_v / 1e6, 3),
        "city_ghsl_pop_2025": round(sum(r["ghsl_pop_2025"] for r in w_audit_rows), 0),
        "city_ms_to_ghsl_ratio": round(tot_ms_a / max(tot_gh_s, 1.0), 4),
        "city_conflated_to_ghsl_ratio": round(tot_cf_a / max(tot_gh_s, 1.0), 4),
        "zero_ms_wards_count": len(zero_w),
        "zero_ms_wards": zero_w[:20],
        "ms_large_blobs_ge1000m2": merged_ge1000,
        "osm_recall_all_buildings_pct": round(100.0 * osm_all_hit / max(len(osm_in), 1), 2),
        "osm_recall_height_levels_pct": round(100.0 * osm_lh_hit / max(len(osm_lh), 1), 2),
        "osm_recall_height_levels_hit": osm_lh_hit,
        "osm_recall_height_levels_total": int(len(osm_lh)),
        "by_ward": w_audit_rows,
    }
    print(f"  [audit] MS/GHSL={audit['city_ms_to_ghsl_ratio']*100:.1f}% -> Confl={audit['city_conflated_to_ghsl_ratio']*100:.1f}% | 0-MS wards={len(zero_w)} | OSM h-recall={audit['osm_recall_height_levels_pct']:.1f}% ({osm_lh_hit}/{len(osm_lh)})")

    # 4. Models (5-fold Spatial Block CV)
    # 4a. Typology (4 strict OSM classes)
    df_t = df[df["gt_type"].notna()].copy().reset_index(drop=True)
    if len(df_t) > 25000:
        # Stratified-friendly random sample keeping all minority classes
        keep_idx = []
        rng = np.random.default_rng(42)
        for cls, grp in df_t.groupby("gt_type"):
            cap = 16000 if cls == "residential_formal" else 6000
            idx = grp.index.to_numpy()
            if len(idx) > cap:
                idx = rng.choice(idx, size=cap, replace=False)
            keep_idx.append(idx)
        df_t = df_t.loc[np.concatenate(keep_idx)].reset_index(drop=True)

    y_t = pd.Categorical(df_t["gt_type"], categories=OSM_CLASSES).codes
    grp_t = _spatial_blocks(df_t, 2000.0)
    gkf = GroupKFold(n_splits=5)

    def _prep(frame, nums, cats, ref_cats=None):
        X = frame[nums + cats].copy()
        for c in nums:
            X[c] = X[c].astype(np.float32).fillna(0.0)
        for c in cats:
            s = X[c].astype(str)
            if ref_cats is not None:
                rc = ref_cats[c]
                s = s.where(s.isin(rc), other=rc[0])
                X[c] = pd.Categorical(s, categories=rc)
            else:
                X[c] = s.astype("category")
        return X

    X_t_full = _prep(df_t, FULL_NUM, CAT_FULL)
    X_t_noz = _prep(df_t, NO_ZONING_NUM, CAT_ROAD)
    ref_t_cats = {c: X_t_full[c].cat.categories for c in CAT_FULL}

    oof_lr = np.zeros(len(df_t), dtype=np.int32)
    oof_noz = np.zeros(len(df_t), dtype=np.int32)
    oof_full = np.zeros(len(df_t), dtype=np.int32)
    for fold, (tr, va) in enumerate(gkf.split(X_t_full, y_t, grp_t)):
        lr = Pipeline([("sc", StandardScaler()), ("clf", LogisticRegression(max_iter=300, class_weight="balanced"))])
        lr.fit(X_t_full[MORPH_COLS].iloc[tr], y_t[tr])
        oof_lr[va] = lr.predict(X_t_full[MORPH_COLS].iloc[va])

        c_noz = lgb.LGBMClassifier(n_estimators=180, learning_rate=0.06, num_leaves=31, class_weight="balanced", random_state=42+fold, n_jobs=4, verbose=-1)
        c_noz.fit(X_t_noz.iloc[tr], y_t[tr], categorical_feature=CAT_ROAD)
        oof_noz[va] = c_noz.predict(X_t_noz.iloc[va])

        c_f = lgb.LGBMClassifier(n_estimators=220, learning_rate=0.06, num_leaves=31, class_weight="balanced", random_state=42+fold, n_jobs=4, verbose=-1)
        c_f.fit(X_t_full.iloc[tr], y_t[tr], categorical_feature=CAT_FULL)
        oof_full[va] = c_f.predict(X_t_full.iloc[va])

    type_exps = [
        {"label_set": "osm_4class_morph_baseline", "model": "logreg_morph", "n_samples": len(df_t),
         "accuracy": round(float(accuracy_score(y_t, oof_lr)), 4), "macro_f1": round(float(f1_score(y_t, oof_lr, average="macro", zero_division=0)), 4)},
        {"label_set": "osm_4class_no_zoning_ablation", "model": "lightgbm", "n_samples": len(df_t),
         "accuracy": round(float(accuracy_score(y_t, oof_noz)), 4), "macro_f1": round(float(f1_score(y_t, oof_noz, average="macro", zero_division=0)), 4)},
        {"label_set": "osm_4class_full_context", "model": "lightgbm", "n_samples": len(df_t),
         "accuracy": round(float(accuracy_score(y_t, oof_full)), 4), "macro_f1": round(float(f1_score(y_t, oof_full, average="macro", zero_division=0)), 4)},
    ]
    print(f"  [type CV] morph={type_exps[0]['macro_f1']:.3f} | no-zone={type_exps[1]['macro_f1']:.3f} | full={type_exps[2]['macro_f1']:.3f} (acc={type_exps[2]['accuracy']*100:.1f}%, n={len(df_t):,})")

    clf_fin = lgb.LGBMClassifier(n_estimators=260, learning_rate=0.05, num_leaves=31, class_weight="balanced", random_state=42, n_jobs=4, verbose=-1)
    clf_fin.fit(X_t_full, y_t, categorical_feature=CAT_FULL)
    X_all_t = _prep(df, FULL_NUM, CAT_FULL, ref_t_cats)
    # Chunked prediction for huge cities
    pred_t_idx = clf_fin.predict(X_all_t)
    df["pred_type"] = np.array([OSM_CLASSES[i] for i in pred_t_idx], dtype=object)

    # Identify dense low-rise informal/vernacular residential proxy (for cities without official slum GeoJSON)
    dense_lr_proxy = (
        (df["pred_type"] == "residential_formal")
        & (df["footprint_m2"] < 75.0)
        & (df["bldg_cov_50m"] > 0.45)
        & (df["ghsl_anbh"] < 7.0)
        & df["gt_floors"].isna()
    )
    df["is_dense_lowrise_proxy"] = dense_lr_proxy.to_numpy(dtype=bool)

    # 4b. Floors regressor (5-fold Spatial Block CV)
    df_f = df[df["gt_floors"].notna()].copy().reset_index(drop=True)
    y_raw = df_f["gt_floors"].to_numpy(dtype=np.float64)
    y_log = np.log1p(y_raw)
    grp_f = _spatial_blocks(df_f, 2000.0)
    X_f = _prep(df_f, FULL_NUM, CAT_FULL)
    ref_f_cats = {c: X_f[c].cat.categories for c in CAT_FULL}

    bins = [-0.1, 3.0, 6.0, 10.0, 16.0, 25.0, 200.0]
    pop_h = np.histogram(df["ghsl_anbh"].to_numpy(), bins=bins)[0].astype(np.float64)
    trn_h = np.histogram(df_f["ghsl_anbh"].to_numpy(), bins=bins)[0].astype(np.float64)
    ratio = np.clip((pop_h / max(pop_h.sum(), 1.0)) / np.maximum(trn_h / max(trn_h.sum(), 1.0), 1e-4), 0.20, 8.0)
    w_idx = np.clip(np.digitize(df_f["ghsl_anbh"].to_numpy(), bins) - 1, 0, len(ratio) - 1)
    sw = (ratio[w_idx] / ratio[w_idx].mean()).astype(np.float32)

    oof_med = np.zeros(len(df_f))
    oof_gh = np.clip(np.round(df_f["ghsl_anbh"].to_numpy() / 3.2), 1.0, 60.0)
    oof_lgb = np.zeros(len(df_f))
    for fold, (tr, va) in enumerate(gkf.split(X_f, y_log, grp_f)):
        oof_med[va] = np.median(y_raw[tr])
        rg = lgb.LGBMRegressor(n_estimators=280, learning_rate=0.05, num_leaves=31, subsample=0.8, colsample_bytree=0.8, random_state=42+fold, n_jobs=4, verbose=-1)
        rg.fit(X_f.iloc[tr], y_log[tr], sample_weight=sw[tr], categorical_feature=CAT_FULL)
        oof_lgb[va] = np.clip(np.expm1(rg.predict(X_f.iloc[va])), 1.0, 90.0)

    def _rm(yt, yp, nm):
        return {
            "model": nm,
            "mae_floors": round(float(mean_absolute_error(yt, yp)), 3),
            "rmse_floors": round(float(np.sqrt(mean_squared_error(yt, yp))), 3),
            "r2_floors": round(float(r2_score(yt, yp)), 4),
            "log_r2_floors": round(float(r2_score(np.log1p(yt), np.log1p(yp))), 4),
            "within_1_floor_pct": round(float(np.mean(np.abs(yt - yp) <= 1.0) * 100.0), 2),
        }

    floor_cv = [
        _rm(y_raw, oof_med, "baseline_city_median"),
        _rm(y_raw, oof_gh, "baseline_ghsl_anbh_div_3.2"),
        _rm(y_raw, oof_lgb, "lightgbm_ghsl_weighted"),
    ]
    print(f"  [floors CV] n={len(df_f):,} | med={floor_cv[0]['log_r2_floors']:.3f} | ghsl={floor_cv[1]['log_r2_floors']:.3f} | lgb={floor_cv[2]['log_r2_floors']:.3f} (MAE={floor_cv[2]['mae_floors']:.2f})")

    r_p50 = lgb.LGBMRegressor(n_estimators=320, learning_rate=0.05, num_leaves=31, subsample=0.8, colsample_bytree=0.8, random_state=42, n_jobs=4, verbose=-1)
    r_p50.fit(X_f, y_log, sample_weight=sw, categorical_feature=CAT_FULL)
    r_q10 = lgb.LGBMRegressor(objective="quantile", alpha=0.10, n_estimators=220, learning_rate=0.06, num_leaves=31, random_state=42, n_jobs=4, verbose=-1)
    r_q10.fit(X_f, y_log, sample_weight=sw, categorical_feature=CAT_FULL)
    r_q90 = lgb.LGBMRegressor(objective="quantile", alpha=0.90, n_estimators=220, learning_rate=0.06, num_leaves=31, random_state=42, n_jobs=4, verbose=-1)
    r_q90.fit(X_f, y_log, sample_weight=sw, categorical_feature=CAT_FULL)

    X_all_f = _prep(df, FULL_NUM, CAT_FULL, ref_f_cats)
    p50_raw = np.clip(np.expm1(r_p50.predict(X_all_f)), 1.0, 80.0).astype(np.float32)
    p10_raw = np.minimum(np.clip(np.expm1(r_q10.predict(X_all_f)), 1.0, 80.0).astype(np.float32), p50_raw)
    p90_raw = np.maximum(np.clip(np.expm1(r_q90.predict(X_all_f)), 1.0, 80.0).astype(np.float32), p50_raw)

    has_gt_fl = df["gt_floors"].notna().to_numpy()
    dlr = df["is_dense_lowrise_proxy"].to_numpy()
    p50_pre = np.where(dlr, np.minimum(p50_raw, 2.2), p50_raw).astype(np.float32)
    f2f = df["pred_type"].map(FLOOR_HEIGHT_M).to_numpy(dtype=np.float32)
    fp = df["footprint_m2"].to_numpy(dtype=np.float32)
    raw_vol = float(np.sum(fp * p50_pre * f2f))
    target_vol = tot_gh_v * min(max(audit["city_conflated_to_ghsl_ratio"], 0.05), 1.0)
    cal_factor = float(np.clip(target_vol / max(raw_vol, 1.0), 0.45, 1.35))
    cmask = (~has_gt_fl) & (~dlr)
    p50 = np.where(cmask, np.clip(p50_pre * cal_factor, 1.0, 80.0), p50_pre).astype(np.float32)
    p10 = np.minimum(np.where(cmask, np.clip(p10_raw * cal_factor, 1.0, 80.0), p10_raw).astype(np.float32), p50)
    p90 = np.maximum(np.where(cmask, np.clip(p90_raw * cal_factor, 1.0, 80.0), p90_raw).astype(np.float32), p50)

    df["pred_floors_p10"] = p10
    df["pred_floors_p50"] = p50
    df["pred_floors_p90"] = p90
    df["est_floor_area_m2"] = (fp * p50).astype(np.float32)
    df["est_sqft"] = (df["est_floor_area_m2"] * SQM_TO_SQFT).astype(np.float32)
    df["est_sqft_p10"] = (fp * p10 * SQM_TO_SQFT).astype(np.float32)
    df["est_sqft_p90"] = (fp * p90 * SQM_TO_SQFT).astype(np.float32)
    modeled_vol = float(np.sum(fp * p50 * f2f))

    models_out = {
        "n_buildings_scored": int(len(df)),
        "typology_best_4class": type_exps[-1],
        "typology_experiments": type_exps,
        "floors_n_train": int(len(df_f)),
        "floors_cv": floor_cv,
        "volume_consistency": {
            "ghsl_calibration_factor": round(cal_factor, 4),
            "modeled_volume_million_m3": round(modeled_vol / 1e6, 2),
            "ghsl_target_volume_cov_adj_million_m3": round(target_vol / 1e6, 2),
            "volume_ratio_to_ghsl_coverage_adj": round(modeled_vol / max(target_vol, 1.0), 3),
            "city_median_pred_floors": round(float(np.median(p50)), 2),
            "city_mean_pred_floors": round(float(np.mean(p50)), 2),
            "city_area_weighted_mean_floors": round(float(df["est_floor_area_m2"].sum() / np.sum(fp)), 2),
        },
    }

    # 5. Occupancy & Ward GHSL E2025 validation
    area = df["est_floor_area_m2"].to_numpy(dtype=np.float64)
    pt = df["pred_type"].astype(str)
    nbc_f = pt.map(NBC_2016_M2_PER_PERSON).fillna(12.5).to_numpy(dtype=np.float64)
    df["occ_nbc_2016_max"] = (area / nbc_f).astype(np.float32)
    is_res = (pt == "residential_formal").to_numpy()
    is_com = (pt == "commercial_office_retail").to_numpy()
    cfg_b = CITY_RES_M2_PER_PERSON["base"]
    res = np.zeros(len(df), dtype=np.float64)
    res[is_res & (~dlr)] = area[is_res & (~dlr)] / cfg_b["formal"]
    res[is_res & dlr] = area[is_res & dlr] / cfg_b["dense_lowrise"]
    res[is_com] = (area[is_com] * cfg_b["commercial_mixed_share"]) / cfg_b["formal"]
    df["est_residents"] = res.astype(np.float32)
    day_occ = np.zeros(len(df), dtype=np.float64)
    for tn, m2pp in MUMBAI_DAYTIME_M2_PER_PERSON.items():
        day_occ[(pt == tn).to_numpy()] = area[(pt == tn).to_numpy()] / m2pp
    df["est_daytime_occ"] = day_occ.astype(np.float32)
    df["est_people_supported_total"] = (df["est_residents"] + df["est_daytime_occ"]).astype(np.float32)

    # 6. City-specific FSI rule engine
    fsi_fn = CITY_FSI_FUNCS[slug]
    widths = df["abutting_road_width_m"].to_numpy(dtype=np.float64)
    pa_arr = df["plot_area_proxy_m2"].to_numpy(dtype=np.float64)
    dt_arr = df["dist_transit_m"].to_numpy(dtype=np.float64)
    lu_arr = df["osm_landuse_cat"].astype(str).to_numpy()
    pt_arr = pt.to_numpy()

    tier_lbl = np.empty(n, dtype=object)
    fsi_basic = np.empty(n, dtype=np.float32)
    fsi_cap = np.empty(n, dtype=np.float32)
    fsi_bonus = np.empty(n, dtype=np.float32)
    regime = np.empty(n, dtype=object)
    excluded = np.zeros(n, dtype=bool)
    for i in range(n):
        if slug == "bengaluru":
            rr = fsi_fn(widths[i], pa_arr[i], dt_arr[i], pt_arr[i], lu_arr[i])
        else:
            rr = fsi_fn(widths[i], dt_arr[i], pt_arr[i], lu_arr[i])
        tier_lbl[i] = rr.tier_label
        fsi_basic[i] = rr.fsi_basic
        fsi_cap[i] = rr.fsi_max_cap
        fsi_bonus[i] = rr.fsi_max_bonus
        regime[i] = rr.regime
        excluded[i] = rr.excluded

    df["road_width_tier"] = tier_lbl
    df["fsi_basic"] = fsi_basic
    df["fsi_max_cap"] = fsi_cap
    df["fsi_max_bonus"] = fsi_bonus
    df["fsi_regime"] = regime
    df["fsi_excluded"] = excluded
    df["realized_fsi_parcel"] = (df["est_floor_area_m2"] / np.maximum(df["plot_area_proxy_m2"], 1.0)).astype(np.float32)
    df["headroom_parcel_sqft"] = (np.maximum(0.0, fsi_cap * df["plot_area_proxy_m2"] - df["est_floor_area_m2"]) * SQM_TO_SQFT).astype(np.float32)
    df["over_cap_parcel"] = df["realized_fsi_parcel"] > df["fsi_max_cap"]

    # 250 m net-buildable grid
    cell_m = 250.0
    gx = (np.floor(df["x_utm"].to_numpy() / cell_m) * cell_m).astype(np.int64)
    gy = (np.floor(df["y_utm"].to_numpy() / cell_m) * cell_m).astype(np.int64)
    df["gx"] = gx
    df["gy"] = gy
    df["cell_id"] = pd.Series(gx).astype(str).to_numpy() + "_" + pd.Series(gy).astype(str).to_numpy()

    # Encode predominant type using mode
    def _dom_type(s):
        return s.mode().iloc[0] if len(s) else "residential_formal"

    grid = df.groupby("cell_id", sort=False).agg(
        gx=("gx", "first"), gy=("gy", "first"),
        ward=("ward", _dom_type),
        bldg_count=("bldg_id", "count"),
        footprint_m2=("footprint_m2", "sum"),
        est_floor_area_m2=("est_floor_area_m2", "sum"),
        est_sqft=("est_sqft", "sum"),
        est_people_supported=("est_people_supported_total", "sum"),
        mean_floors=("pred_floors_p50", "mean"),
        mean_road_width_m=("abutting_road_width_m", "mean"),
        fsi_cap_mean=("fsi_max_cap", "mean"),
        fsi_bonus_mean=("fsi_max_bonus", "mean"),
        dense_lr_share=("is_dense_lowrise_proxy", "mean"),
        dom_type=("pred_type", _dom_type),
        cx_lon=("lon", "mean"), cy_lat=("lat", "mean"),
    ).reset_index()

    cell_area_m2 = cell_m * cell_m
    cells_gdf = gpd.GeoDataFrame(
        {"cell_id": grid["cell_id"].values},
        geometry=[box(x, y, x + cell_m, y + cell_m) for x, y in zip(grid["gx"], grid["gy"])],
        crs=spec.utm_epsg,
    )
    land_a = np.minimum(cells_gdf.geometry.intersection(city_union).area.to_numpy(dtype=np.float64), cell_area_m2)
    rj = gpd.sjoin(cells_gdf, osm_roads[["width_m", "geometry"]], how="inner", predicate="intersects")
    road_a = np.zeros(len(grid), dtype=np.float64)
    if len(rj) > 0:
        cg = cells_gdf.geometry.to_numpy()[rj.index.to_numpy()]
        rg = osm_roads.geometry.to_numpy()[rj["index_right"].to_numpy()]
        ra = shp_length(shp_intersection(cg, rg)) * rj["width_m"].to_numpy(dtype=np.float64)
        rs = pd.DataFrame({"idx": rj.index.to_numpy(), "ra": ra}).groupby("idx")["ra"].sum()
        road_a[rs.index.to_numpy()] = np.minimum(rs.to_numpy(), cell_area_m2 * 0.45)

    nonb = osm_lu[osm_lu["landuse_cat"].isin(["airport_port", "water", "green_ndz"])].reset_index(drop=True)
    nonb_a = np.zeros(len(grid), dtype=np.float64)
    if len(nonb) > 0:
        nbj = gpd.sjoin(cells_gdf, nonb[["geometry"]], how="inner", predicate="intersects")
        if len(nbj) > 0:
            ia = shp_area(shp_intersection(cells_gdf.geometry.to_numpy()[nbj.index.to_numpy()], nonb.geometry.to_numpy()[nbj["index_right"].to_numpy()]))
            ns = pd.DataFrame({"idx": nbj.index.to_numpy(), "ia": ia}).groupby("idx")["ia"].sum()
            nonb_a[ns.index.to_numpy()] = ns.to_numpy()

    raw_net = land_a - road_a - nonb_a
    fb_net = np.maximum(land_a - road_a, grid["footprint_m2"].to_numpy(dtype=np.float64))
    net_a = np.where(raw_net >= grid["footprint_m2"].to_numpy(dtype=np.float64) * 0.8, raw_net, fb_net)
    net_a = np.clip(net_a, np.maximum(grid["footprint_m2"].to_numpy(dtype=np.float64), 2500.0), cell_area_m2)

    grid["net_buildable_area_m2"] = net_a.astype(np.float32)
    grid["realized_fsi_grid"] = (grid["est_floor_area_m2"] / net_a).astype(np.float32)
    grid["utilization"] = (grid["realized_fsi_grid"] / np.maximum(grid["fsi_cap_mean"], 0.1)).astype(np.float32)
    grid["headroom_sqft"] = (np.maximum(0.0, grid["fsi_cap_mean"] * net_a - grid["est_floor_area_m2"]) * SQM_TO_SQFT).astype(np.float32)
    grid["over_cap_grid"] = grid["realized_fsi_grid"] > grid["fsi_cap_mean"]

    # Ward summary + GHSL E2025 validation
    wa_map = {r["ward"]: r for r in w_audit_rows}
    valid_b = df[~df["fsi_excluded"] & (df["plot_area_proxy_m2"] >= 25.0)].copy()
    valid_g = grid[grid["bldg_count"] >= 3].copy()

    w_rows = []
    for w in wards["ward"]:
        gw = df[df["ward"] == w]
        wb = valid_b[valid_b["ward"] == w]
        wa = wa_map[w]
        conf_cov = float(wa["conflated_to_ghsl_coverage_ratio"])
        scale = float(np.clip(1.0 / max(conf_cov, 0.35), 1.0, 2.5))
        res_raw = float(gw["est_residents"].sum())
        w_rows.append({
            "ward": w,
            "ms_buildings": wa["ms_buildings"],
            "osm_gapfill_buildings": wa["osm_gapfill_buildings"],
            "ms_to_ghsl_coverage_ratio": wa["ms_to_ghsl_coverage_ratio"],
            "conflated_to_ghsl_coverage_ratio": conf_cov,
            "est_sqft": round(float(gw["est_sqft"].sum()), 0),
            "est_residents_raw": round(res_raw, 0),
            "est_residents_cov_adj": round(res_raw * scale, 0),
            "est_daytime_occ": round(float(gw["est_daytime_occ"].sum()), 0),
            "ghsl_pop_2025": wa["ghsl_pop_2025"],
            "parcel_fsi_median": round(float(wb["realized_fsi_parcel"].median()), 3) if len(wb) else 0.0,
            "perm_fsi_cap_mean": round(float(wb["fsi_max_cap"].mean()), 3) if len(wb) else 0.0,
            "pct_over_cap": round(float(wb["over_cap_parcel"].mean() * 100.0), 2) if len(wb) else 0.0,
            "headroom_million_sqft": round(float(wb["headroom_parcel_sqft"].sum() / 1e6), 2) if len(wb) else 0.0,
        })
    wdf = pd.DataFrame(w_rows)
    wdf.to_csv(odir / "ward_summary.csv", index=False)

    # Ward GHSL E2025 correlation (filter out tiny zero-pop wards)
    wv = wdf[wdf["ghsl_pop_2025"] > 500]
    rp_r, _ = pearsonr(wv["ghsl_pop_2025"], wv["est_residents_raw"])
    rs_r, _ = spearmanr(wv["ghsl_pop_2025"], wv["est_residents_raw"])
    rp_a, _ = pearsonr(wv["ghsl_pop_2025"], wv["est_residents_cov_adj"])
    rs_a, _ = spearmanr(wv["ghsl_pop_2025"], wv["est_residents_cov_adj"])
    tot_gh_pop = float(wdf["ghsl_pop_2025"].sum())
    tot_res_raw = float(wdf["est_residents_raw"].sum())
    tot_res_adj = float(wdf["est_residents_cov_adj"].sum())
    mape_raw = float(np.mean(np.abs(wv["est_residents_raw"] - wv["ghsl_pop_2025"]) / wv["ghsl_pop_2025"]) * 100.0)
    mape_adj = float(np.mean(np.abs(wv["est_residents_cov_adj"] - wv["ghsl_pop_2025"]) / wv["ghsl_pop_2025"]) * 100.0)

    occ_out = {
        "city_totals": {
            "total_buildings": int(len(df)),
            "total_footprint_km2": round(tot_cf_a / 1e6, 3),
            "total_floor_area_km2": round(float(df["est_floor_area_m2"].sum() / 1e6), 2),
            "total_billion_sqft": round(float(df["est_sqft"].sum() / 1e9), 3),
            "total_billion_sqft_p10": round(float(df["est_sqft_p10"].sum() / 1e9), 3),
            "total_billion_sqft_p90": round(float(df["est_sqft_p90"].sum() / 1e9), 3),
            "est_residents_raw": round(tot_res_raw, 0),
            "est_residents_cov_adj": round(tot_res_adj, 0),
            "est_daytime_occ": round(float(df["est_daytime_occ"].sum()), 0),
            "occ_nbc_2016_max": round(float(df["occ_nbc_2016_max"].sum()), 0),
            "ghsl_pop_2025": round(tot_gh_pop, 0),
        },
        "validations_wards": [
            {"comparison": "conflated_raw_vs_ghsl_2025", "n_wards": int(len(wv)), "obs_total": round(tot_gh_pop, 0), "pred_total": round(tot_res_raw, 0),
             "pred_to_obs_ratio": round(tot_res_raw / max(tot_gh_pop, 1.0), 3), "pearson_r": round(float(rp_r), 4), "spearman_rho": round(float(rs_r), 4), "mape_pct": round(mape_raw, 2)},
            {"comparison": "cov_adj_vs_ghsl_2025", "n_wards": int(len(wv)), "obs_total": round(tot_gh_pop, 0), "pred_total": round(tot_res_adj, 0),
             "pred_to_obs_ratio": round(tot_res_adj / max(tot_gh_pop, 1.0), 3), "pearson_r": round(float(rp_a), 4), "spearman_rho": round(float(rs_a), 4), "mape_pct": round(mape_adj, 2)},
        ],
    }

    # Road-width tier summary (common 5-tier axis)
    tier_rows = []
    for t_lbl in ("<9m", "9–12m", "12–18m", "18–27m", "≥27m"):
        st = valid_b[valid_b["road_width_tier"] == t_lbl]
        vals = st["realized_fsi_parcel"].to_numpy(dtype=np.float64)
        tier_rows.append({
            "tier": t_lbl,
            "n_buildings": int(len(st)),
            "cap_fsi_mean": round(float(st["fsi_max_cap"].mean()), 3) if len(st) else None,
            "bonus_fsi_mean": round(float(st["fsi_max_bonus"].mean()), 3) if len(st) else None,
            "parcel_fsi_median": round(float(np.median(vals)), 3) if len(vals) else None,
            "parcel_fsi_p25": round(float(np.quantile(vals, 0.25)), 3) if len(vals) else None,
            "parcel_fsi_p75": round(float(np.quantile(vals, 0.75)), 3) if len(vals) else None,
            "parcel_fsi_p90": round(float(np.quantile(vals, 0.90)), 3) if len(vals) else None,
            "pct_over_cap": round(float((vals > st["fsi_max_cap"].to_numpy()).mean() * 100.0), 2) if len(vals) else None,
        })

    tot_hr_sqft = float(valid_b["headroom_parcel_sqft"].sum())
    tot_hr_res = float(valid_b.loc[valid_b["pred_type"] == "residential_formal", "headroom_parcel_sqft"].sum() / SQM_TO_SQFT / cfg_b["formal"])
    fsi_out = {
        "n_buildings_analyzed": int(len(valid_b)),
        "n_grid_cells_active": int(len(grid)),
        "n_grid_cells_ge3_bldgs": int(len(valid_g)),
        "is_uncapped_envelope": spec.is_uncapped,
        "city_fsi_summary": {
            "parcel_fsi_median": round(float(valid_b["realized_fsi_parcel"].median()), 3),
            "parcel_fsi_mean": round(float(valid_b["realized_fsi_parcel"].mean()), 3),
            "parcel_fsi_weighted": round(float(valid_b["est_floor_area_m2"].sum() / max(valid_b["plot_area_proxy_m2"].sum(), 1.0)), 3),
            "perm_cap_mean": round(float(valid_b["fsi_max_cap"].mean()), 3),
            "perm_bonus_mean": round(float(valid_b["fsi_max_bonus"].mean()), 3),
            "grid_250m_net_fsi_median": round(float(valid_g["realized_fsi_grid"].median()), 3),
            "grid_250m_net_fsi_p90": round(float(valid_g["realized_fsi_grid"].quantile(0.90)), 3),
            "parcel_utilization_median": round(float((valid_b["realized_fsi_parcel"] / np.maximum(valid_b["fsi_max_cap"], 0.1)).median()), 3),
            "pct_buildings_over_cap": round(float(valid_b["over_cap_parcel"].mean() * 100.0), 2),
            "pct_grid_over_cap": round(float(valid_g["over_cap_grid"].mean() * 100.0), 2),
            "untapped_headroom_billion_sqft": round(tot_hr_sqft / 1e9, 3),
            "untapped_res_extra_capacity": round(tot_hr_res, 0),
        },
        "correlations": {
            "parcel_all_vs_cap": _safe_corr(valid_b["fsi_max_cap"].to_numpy(), valid_b["realized_fsi_parcel"].to_numpy()),
            "parcel_road_width_vs_realized": _safe_corr(valid_b["abutting_road_width_m"].to_numpy(), valid_b["realized_fsi_parcel"].to_numpy()),
            "grid_250m_all_vs_cap": _safe_corr(valid_g["fsi_cap_mean"].to_numpy(), valid_g["realized_fsi_grid"].to_numpy()),
            "grid_250m_road_width_vs_realized": _safe_corr(valid_g["mean_road_width_m"].to_numpy(), valid_g["realized_fsi_grid"].to_numpy()),
        },
        "by_road_tier": tier_rows,
        "regime_counts": df["fsi_regime"].value_counts().to_dict(),
    }

    # Export compact grid_250m.json (same schema as Mumbai!)
    type_to_idx = {t: i for i, t in enumerate(ALL_5_CLASSES)}
    rows = []
    for r in grid.itertuples(index=False):
        rows.append([
            round(float(r.cx_lon), 5),
            round(float(r.cy_lat), 5),
            round(float(r.est_sqft) / 1e3, 1),
            int(type_to_idx.get(r.dom_type, 0)),
            round(float(r.est_people_supported), 0),
            round(float(r.realized_fsi_grid), 2),
            round(float(r.fsi_cap_mean), 2),
            round(float(r.utilization), 2),
            round(float(r.mean_floors), 1),
            int(r.bldg_count),
            str(r.ward),
            round(float(r.dense_lr_share), 2),
            round(float(r.headroom_sqft) / 1e3, 1),
        ])
    grid_payload = {
        "city": slug,
        "cols": ["lon", "lat", "sqft_k", "type_idx", "people", "real_fsi", "perm_fsi", "util", "floors", "n", "ward", "slum", "headroom_k"],
        "types": ALL_5_CLASSES,
        "bounds": {
            "min_lon": round(float(grid["cx_lon"].min()), 5),
            "max_lon": round(float(grid["cx_lon"].max()), 5),
            "min_lat": round(float(grid["cy_lat"].min()), 5),
            "max_lat": round(float(grid["cy_lat"].max()), 5),
        },
        "cells": rows,
    }
    (odir / "grid_250m.json").write_text(json.dumps(grid_payload, separators=(",", ":")))
    grid.to_parquet(odir / "grid_250m.parquet", index=False)
    (odir / "ingest_stats.json").write_text(json.dumps(ingest_stats, indent=2))
    (odir / "ms_coverage_audit.json").write_text(json.dumps(audit, indent=2))
    (odir / "model_metrics.json").write_text(json.dumps(models_out, indent=2))
    (odir / "occupancy_validation.json").write_text(json.dumps(occ_out, indent=2))
    (odir / "fsi_analysis.json").write_text(json.dumps(fsi_out, indent=2))

    city_summary = {
        "slug": slug,
        "display_name": spec.display_name,
        "state": spec.state,
        "authority": spec.authority,
        "fsi_regime_name": spec.fsi_regime_name,
        "fsi_regime_short": spec.fsi_regime_short,
        "is_uncapped": spec.is_uncapped,
        "microsoft": ingest_stats["microsoft"],
        "coverage_audit": {k: v for k, v in audit.items() if k != "by_ward"},
        "models": models_out,
        "occupancy": occ_out,
        "fsi": fsi_out,
        "wards_count": int(len(wards)),
    }
    (odir / "city_summary.json").write_text(json.dumps(city_summary, indent=2))

    print(
        f"  [done:{slug}] {len(df):,} bldgs | {occ_out['city_totals']['total_billion_sqft']:.2f}B sqft | "
        f"res={tot_res_adj/1e6:.2f}M vs GHSL {tot_gh_pop/1e6:.2f}M (r={rp_a:.3f}, ρ={rs_a:.3f}) | "
        f"grid FSI med={fsi_out['city_fsi_summary']['grid_250m_net_fsi_median']:.2f}, "
        f"ρ(grid)={fsi_out['correlations']['grid_250m_all_vs_cap']['spearman_rho']} | {time.time()-t0:.1f}s"
    )
    return city_summary


def main() -> None:
    import sys
    sync_mumbai_to_cities()
    slugs = sys.argv[1:] if len(sys.argv) > 1 else list(NEW_CITY_SLUGS)
    for slug in slugs:
        run_city(slug)


if __name__ == "__main__":
    main()
