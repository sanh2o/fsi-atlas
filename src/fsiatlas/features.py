"""Feature engineering, morphological parcel proxies, GHSL sampling & OSM GT matching."""

from __future__ import annotations

import json
import math
import time
from typing import Any

import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
from pyproj import Transformer
from scipy.spatial import cKDTree, Voronoi
from shapely import area as shp_area
from shapely import buffer as shp_buffer
from shapely import intersection as shp_intersection
from shapely import length as shp_length
from shapely import minimum_rotated_rectangle as shp_mrr
from shapely import polygons as shp_polygons
from shapely import convex_hull as shp_convex_hull
from shapely import get_num_coordinates
from shapely.geometry import Point, Polygon
from shapely.ops import unary_union
from shapely.validation import make_valid

from fsiatlas.config import (
    GHSL_CLIP_DIR,
    MOLLWEIDE,
    MUMBAI_CBDS,
    PROC_DIR,
    UTM_MUMBAI,
    WGS84,
)


def _compute_morphology(geoms: np.ndarray) -> pd.DataFrame:
    """Compute vectorized 2D building polygon morphology metrics."""
    a = np.maximum(shp_area(geoms), 1e-3)
    p = np.maximum(shp_length(geoms), 1e-3)
    compactness = np.clip((4.0 * np.pi * a) / (p * p), 0.0, 1.0)

    # Convexity
    ch_a = np.maximum(shp_area(shp_convex_hull(geoms)), a)
    convexity = np.clip(a / ch_a, 0.0, 1.0)

    # Vertex count
    n_verts = np.maximum(get_num_coordinates(geoms) - 1, 3)

    # Minimum rotated rectangle length & width
    mrr = shp_mrr(geoms)
    mrr_a = np.maximum(shp_area(mrr), a)
    rectangularity = np.clip(a / mrr_a, 0.0, 1.0)

    # Extract side lengths from MRR coordinates
    coords_len = np.empty(len(geoms), dtype=np.float32)
    coords_wid = np.empty(len(geoms), dtype=np.float32)
    for i, g in enumerate(mrr):
        try:
            c = np.asarray(g.exterior.coords)
            if len(c) >= 4:
                d1 = math.hypot(c[1, 0] - c[0, 0], c[1, 1] - c[0, 1])
                d2 = math.hypot(c[2, 0] - c[1, 0], c[2, 1] - c[1, 1])
                coords_len[i] = max(d1, d2, 0.5)
                coords_wid[i] = max(min(d1, d2), 0.5)
            else:
                side = math.sqrt(a[i])
                coords_len[i] = side
                coords_wid[i] = side
        except Exception:
            side = math.sqrt(a[i])
            coords_len[i] = side
            coords_wid[i] = side

    elongation = np.clip(coords_len / coords_wid, 1.0, 50.0)

    return pd.DataFrame({
        "footprint_m2": a.astype(np.float32),
        "log_footprint_m2": np.log1p(a).astype(np.float32),
        "perimeter_m": p.astype(np.float32),
        "compactness": compactness.astype(np.float32),
        "mrr_length_m": coords_len,
        "mrr_width_m": coords_wid,
        "elongation": elongation.astype(np.float32),
        "rectangularity": rectangularity.astype(np.float32),
        "convexity": convexity.astype(np.float32),
        "vertex_count": n_verts.astype(np.int32),
    })


def _compute_voronoi_plot_proxy(
    xs: np.ndarray,
    ys: np.ndarray,
    geoms: np.ndarray,
    footprint_m2: np.ndarray,
    max_radius_m: float = 30.0,
) -> np.ndarray:
    """Compute clipped Voronoi parcel-proxy area per building centroid.

    Clips each Voronoi cell to a max_radius_m buffer around the building polygon
    to prevent coastal, forest, and park edge explosions.
    """
    n = len(xs)
    minx, maxx = float(xs.min()) - 5000.0, float(xs.max()) + 5000.0
    miny, maxy = float(ys.min()) - 5000.0, float(ys.max()) + 5000.0
    # Add 4 far bounding points so every real building centroid has a finite Voronoi cell
    pts = np.vstack([
        np.column_stack([xs, ys]),
        np.array([[minx, miny], [maxx, miny], [maxx, maxy], [minx, maxy]]),
    ])

    t0 = time.time()
    # Slight jitter avoids exact duplicate centroids causing Qhull degeneracy
    rng = np.random.default_rng(42)
    pts[:n] += rng.normal(0.0, 1e-3, size=(n, 2))
    vor = Voronoi(pts, qhull_options="Qbb Qc Qz")

    cap_area = np.full(n, math.pi * max_radius_m * max_radius_m, dtype=np.float64)
    plot_area = np.empty(n, dtype=np.float32)

    # Vectorized clipping only where raw Voronoi cell could exceed cap or for accuracy
    # Compute raw shoelace area fast first
    verts = vor.vertices
    point_region = vor.point_region
    regions = vor.regions

    need_clip_idx = []
    raw_areas = np.zeros(n, dtype=np.float64)
    for i in range(n):
        reg = regions[point_region[i]]
        if not reg or -1 in reg or len(reg) < 3:
            need_clip_idx.append(i)
            raw_areas[i] = cap_area[i]
            continue
        poly_xy = verts[reg]
        # Shoelace formula
        px = poly_xy[:, 0]
        py = poly_xy[:, 1]
        a = 0.5 * abs(float(np.dot(px, np.roll(py, -1)) - np.dot(py, np.roll(px, -1))))
        raw_areas[i] = a
        # Check if any vertex is farther than max_radius_m from centroid
        max_d2 = float(np.max((px - xs[i]) ** 2 + (py - ys[i]) ** 2))
        if max_d2 > (max_radius_m * max_radius_m):
            need_clip_idx.append(i)

    plot_area[:] = np.maximum(raw_areas, footprint_m2).astype(np.float32)

    # Exact polygon clipping for edge/large cells
    if need_clip_idx:
        idx_arr = np.array(need_clip_idx, dtype=np.int32)
        clip_polys = []
        valid_mask = []
        for i in idx_arr:
            reg = regions[point_region[i]]
            if not reg or -1 in reg or len(reg) < 3:
                clip_polys.append(None)
                valid_mask.append(False)
            else:
                try:
                    clip_polys.append(Polygon(verts[reg]))
                    valid_mask.append(True)
                except Exception:
                    clip_polys.append(None)
                    valid_mask.append(False)
        valid_idx = [idx_arr[k] for k, ok in enumerate(valid_mask) if ok]
        valid_cells = [clip_polys[k] for k, ok in enumerate(valid_mask) if ok]
        if valid_cells:
            bufs = shp_buffer(geoms[valid_idx], max_radius_m, quad_segs=6)
            inter = shp_intersection(np.array(valid_cells, dtype=object), bufs)
            clipped_a = shp_area(inter)
            plot_area[valid_idx] = np.maximum(clipped_a, footprint_m2[valid_idx]).astype(np.float32)
        invalid_idx = [idx_arr[k] for k, ok in enumerate(valid_mask) if not ok]
        if invalid_idx:
            fallback_a = shp_area(shp_buffer(geoms[invalid_idx], max_radius_m * 0.5, quad_segs=4))
            plot_area[invalid_idx] = np.maximum(fallback_a, footprint_m2[invalid_idx]).astype(np.float32)

    print(f"  [voronoi] computed {n:,} parcel proxies in {time.time() - t0:.1f}s ({len(need_clip_idx):,} clipped)")
    return plot_area


def _compute_neighborhood_context(
    xs: np.ndarray, ys: np.ndarray, footprint_m2: np.ndarray
) -> pd.DataFrame:
    """Fast KDTree local urban context features (50m, 150m, 300m radii + NN distances)."""
    t0 = time.time()
    coords = np.column_stack([xs, ys])
    tree = cKDTree(coords)
    n = len(xs)

    dists, _ = tree.query(coords, k=4, workers=4)
    nn1 = dists[:, 1].astype(np.float32)
    nn3 = dists[:, 1:4].mean(axis=1).astype(np.float32)

    # Chunked radius counts & sums to keep RAM tiny
    cnt_50 = np.zeros(n, dtype=np.int32)
    sum_50 = np.zeros(n, dtype=np.float32)
    cnt_150 = np.zeros(n, dtype=np.int32)
    sum_150 = np.zeros(n, dtype=np.float32)
    mean_150 = np.zeros(n, dtype=np.float32)
    std_150 = np.zeros(n, dtype=np.float32)
    cnt_300 = np.zeros(n, dtype=np.int32)
    sum_300 = np.zeros(n, dtype=np.float32)

    chunk = 10000
    for start in range(0, n, chunk):
        end = min(start + chunk, n)
        c_sub = coords[start:end]

        nb50 = tree.query_ball_point(c_sub, r=50.0, workers=4)
        for j, nbrs in enumerate(nb50):
            i = start + j
            cnt_50[i] = max(len(nbrs) - 1, 0)
            sum_50[i] = float(footprint_m2[nbrs].sum())

        nb150 = tree.query_ball_point(c_sub, r=150.0, workers=4)
        for j, nbrs in enumerate(nb150):
            i = start + j
            vals = footprint_m2[nbrs]
            cnt_150[i] = max(len(nbrs) - 1, 0)
            sum_150[i] = float(vals.sum())
            mean_150[i] = float(vals.mean())
            std_150[i] = float(vals.std()) if len(vals) > 1 else 0.0

        nb300 = tree.query_ball_point(c_sub, r=300.0, workers=4)
        for j, nbrs in enumerate(nb300):
            i = start + j
            cnt_300[i] = max(len(nbrs) - 1, 0)
            sum_300[i] = float(footprint_m2[nbrs].sum())

    cov_50 = np.clip(sum_50 / (math.pi * 50.0 * 50.0), 0.0, 1.0).astype(np.float32)
    cov_150 = np.clip(sum_150 / (math.pi * 150.0 * 150.0), 0.0, 1.0).astype(np.float32)
    cov_300 = np.clip(sum_300 / (math.pi * 300.0 * 300.0), 0.0, 1.0).astype(np.float32)

    print(f"  [context] KDTree 50/150/300m stats in {time.time() - t0:.1f}s")
    return pd.DataFrame({
        "nn1_dist_m": nn1,
        "nn3_mean_dist_m": nn3,
        "bldg_cnt_50m": cnt_50,
        "bldg_cov_50m": cov_50,
        "bldg_cnt_150m": cnt_150,
        "bldg_cov_150m": cov_150,
        "bldg_mean_area_150m": mean_150,
        "bldg_std_area_150m": std_150,
        "bldg_cnt_300m": cnt_300,
        "bldg_cov_300m": cov_300,
    })


def _sample_ghsl_rasters(xs: np.ndarray, ys: np.ndarray) -> pd.DataFrame:
    """Sample all 6 clipped GHSL 100m rasters at building centroids."""
    tr = Transformer.from_crs(UTM_MUMBAI, MOLLWEIDE, always_xy=True)
    mx, my = tr.transform(xs, ys)
    coords = list(zip(mx.tolist(), my.tolist()))

    cols: dict[str, np.ndarray] = {}
    for key in ("anbh", "built_s", "built_v", "built_v_nres", "pop", "land"):
        path = GHSL_CLIP_DIR / f"{key}.tif"
        with rasterio.open(path) as src:
            nodata = src.nodata
            vals = np.fromiter((v[0] for v in src.sample(coords)), dtype=np.float32, count=len(coords))
            if nodata is not None:
                vals = np.where(vals == nodata, 0.0, vals)
            vals = np.where(np.isfinite(vals) & (vals > 0), vals, 0.0)
            cols[f"ghsl_{key}"] = vals

    df = pd.DataFrame(cols)
    df["ghsl_nres_share"] = np.clip(
        df["ghsl_built_v_nres"] / np.maximum(df["ghsl_built_v"], 1.0), 0.0, 1.0
    ).astype(np.float32)
    df["ghsl_implied_height_m"] = np.clip(
        df["ghsl_built_v"] / np.maximum(df["ghsl_built_s"], 1.0), 0.0, 120.0
    ).astype(np.float32)
    df["ghsl_bldg_density_100m"] = np.clip(df["ghsl_built_s"] / 10000.0, 0.0, 1.0).astype(np.float32)
    return df


def _compute_ghsl_coverage_audit(
    wards: gpd.GeoDataFrame,
    slums: gpd.GeoDataFrame,
    ms_df: pd.DataFrame,
    centroids_gdf: gpd.GeoDataFrame,
) -> dict[str, Any]:
    """Compare total Microsoft building footprint area vs GHSL BUILT_S per ward & slum."""
    from rasterio.mask import mask as rio_mask

    built_s_path = GHSL_CLIP_DIR / "built_s.tif"
    pop_path = GHSL_CLIP_DIR / "pop.tif"
    built_v_path = GHSL_CLIP_DIR / "built_v.tif"

    wards_moll = wards.to_crs(MOLLWEIDE)
    slums_moll = slums.to_crs(MOLLWEIDE)

    def _sum_raster_poly(path, geom):
        with rasterio.open(path) as src:
            out, _ = rio_mask(src, [geom], crop=True, filled=True, nodata=0.0)
            arr = out[0].astype(np.float64)
            return float(np.sum(arr[arr > 0]))

    ward_rows = []
    for i, row in wards_moll.iterrows():
        w = row["ward"]
        g = row.geometry
        ghsl_bs = _sum_raster_poly(built_s_path, g)
        ghsl_pop = _sum_raster_poly(pop_path, g)
        ghsl_bv = _sum_raster_poly(built_v_path, g)
        sub_all = ms_df[ms_df["ward"] == w]
        sub_ms = sub_all[sub_all["footprint_source"] == "microsoft"]
        sub_osm = sub_all[sub_all["footprint_source"] == "osm_gapfill"]
        ms_area = float(sub_ms["footprint_m2"].sum())
        osm_area = float(sub_osm["footprint_m2"].sum())
        conf_area = ms_area + osm_area
        ward_rows.append({
            "ward": w,
            "is_island_city": bool(row["is_island_city"]),
            "ms_buildings": int(len(sub_ms)),
            "osm_gapfill_buildings": int(len(sub_osm)),
            "conflated_buildings": int(len(sub_all)),
            "ms_footprint_m2": round(ms_area, 1),
            "osm_gapfill_footprint_m2": round(osm_area, 1),
            "conflated_footprint_m2": round(conf_area, 1),
            "ghsl_built_s_m2": round(ghsl_bs, 1),
            "ghsl_built_v_m3": round(ghsl_bv, 1),
            "ghsl_pop_2025": round(ghsl_pop, 1),
            "ms_to_ghsl_coverage_ratio": round(ms_area / max(ghsl_bs, 1.0), 4),
            "conflated_to_ghsl_coverage_ratio": round(conf_area / max(ghsl_bs, 1.0), 4),
        })

    # Slum vs Non-slum comparison using exact 5x5 sub-pixel fractional overlap (20m grid)
    from rasterio.features import rasterize
    from affine import Affine

    slum_union = unary_union(slums_moll.geometry)
    with rasterio.open(built_s_path) as src:
        bs_arr = src.read(1).astype(np.float64)
        bs_arr = np.where((bs_arr > 0) & np.isfinite(bs_arr), bs_arr, 0.0)
        h, w_px = bs_arr.shape
        t = src.transform
        sub = 5
        sub_t = t * Affine.scale(1.0 / sub, 1.0 / sub)
        sub_mask = rasterize(
            [(slum_union, 1)],
            out_shape=(h * sub, w_px * sub),
            transform=sub_t,
            fill=0,
            dtype=np.uint8,
        )
        frac_slum = sub_mask.reshape(h, sub, w_px, sub).mean(axis=(1, 3))
        ghsl_slum_bs = float(np.sum(bs_arr * frac_slum))

    ghsl_total_bs = sum(r["ghsl_built_s_m2"] for r in ward_rows)
    ms_only_df = ms_df[ms_df["footprint_source"] == "microsoft"]
    ms_slum_area = float(ms_only_df.loc[ms_only_df["in_slum_cluster"], "footprint_m2"].sum())
    ms_nonslum_area = float(ms_only_df.loc[~ms_only_df["in_slum_cluster"], "footprint_m2"].sum())
    ms_total_area = ms_slum_area + ms_nonslum_area
    conf_total_area = float(ms_df["footprint_m2"].sum())
    ghsl_nonslum_bs = max(ghsl_total_bs - ghsl_slum_bs, 1.0)
    slum_merged_blobs = int(((ms_only_df["in_slum_cluster"]) & (ms_only_df["footprint_m2"] >= 1000.0)).sum())
    slum_merged_area_km2 = float(ms_only_df.loc[(ms_only_df["in_slum_cluster"]) & (ms_only_df["footprint_m2"] >= 1000.0), "footprint_m2"].sum() / 1e6)
    zero_ms_wards = [r["ward"] for r in ward_rows if r["ms_buildings"] == 0]

    # Compute MS recall on OSM-labeled buildings inside BMC wards
    osm_bldgs = gpd.read_parquet(PROC_DIR / "osm_buildings.parquet")
    ms_polys = gpd.read_parquet(PROC_DIR / "ms_buildings_mumbai.parquet")
    wu = wards.geometry.union_all()
    osm_lh = osm_bldgs[osm_bldgs["levels"].notna() | osm_bldgs["height_m"].notna()].copy()
    osm_lh = osm_lh[osm_lh.geometry.centroid.within(wu)].reset_index(drop=True)
    jn = gpd.sjoin(osm_lh[["osm_id", "geometry"]], ms_polys[["bldg_id", "geometry"]], how="inner", predicate="intersects")
    osm_lh_hit = int(jn["osm_id"].nunique())
    osm_lh_tot = int(len(osm_lh))
    osm_all_in = osm_bldgs[osm_bldgs.geometry.centroid.within(wu)].reset_index(drop=True)
    ja = gpd.sjoin(osm_all_in[["osm_id", "geometry"]], ms_polys[["bldg_id", "geometry"]], how="inner", predicate="intersects")
    osm_all_hit = int(ja["osm_id"].nunique())
    osm_all_tot = int(len(osm_all_in))

    audit = {
        "city_ms_buildings": int(len(ms_only_df)),
        "city_osm_gapfill_buildings": int((ms_df["footprint_source"] == "osm_gapfill").sum()),
        "city_conflated_buildings": int(len(ms_df)),
        "city_ms_footprint_km2": round(ms_total_area / 1e6, 3),
        "city_conflated_footprint_km2": round(conf_total_area / 1e6, 3),
        "city_ghsl_built_s_km2": round(ghsl_total_bs / 1e6, 3),
        "city_ghsl_built_v_million_m3": round(sum(r["ghsl_built_v_m3"] for r in ward_rows) / 1e6, 3),
        "city_ghsl_pop_2025": round(sum(r["ghsl_pop_2025"] for r in ward_rows), 0),
        "city_ms_to_ghsl_ratio": round(ms_total_area / max(ghsl_total_bs, 1.0), 4),
        "city_conflated_to_ghsl_ratio": round(conf_total_area / max(ghsl_total_bs, 1.0), 4),
        "zero_ms_wards": zero_ms_wards,
        "zero_ms_wards_count": len(zero_ms_wards),
        "slum_polygon_area_km2": round(float(slum_union.area / 1e6), 3),
        "slum_ms_buildings": int(ms_only_df["in_slum_cluster"].sum()),
        "slum_ms_footprint_km2": round(ms_slum_area / 1e6, 3),
        "slum_ghsl_built_s_km2": round(ghsl_slum_bs / 1e6, 3),
        "slum_ms_to_ghsl_ratio": round(ms_slum_area / max(ghsl_slum_bs, 1.0), 4),
        "slum_merged_blobs_ge1000m2": slum_merged_blobs,
        "slum_merged_area_km2": round(slum_merged_area_km2, 3),
        "slum_merged_share_of_slum_ms_pct": round(100.0 * slum_merged_area_km2 / max(ms_slum_area / 1e6, 1e-6), 2),
        "nonslum_ms_footprint_km2": round(ms_nonslum_area / 1e6, 3),
        "nonslum_ghsl_built_s_km2": round(ghsl_nonslum_bs / 1e6, 3),
        "nonslum_ms_to_ghsl_ratio": round(ms_nonslum_area / ghsl_nonslum_bs, 4),
        "osm_recall_all_buildings_pct": round(100.0 * osm_all_hit / max(osm_all_tot, 1), 2),
        "osm_recall_all_hit": osm_all_hit,
        "osm_recall_all_total": osm_all_tot,
        "osm_recall_height_levels_pct": round(100.0 * osm_lh_hit / max(osm_lh_tot, 1), 2),
        "osm_recall_height_levels_hit": osm_lh_hit,
        "osm_recall_height_levels_total": osm_lh_tot,
        "by_ward": ward_rows,
    }
    return audit


def _compute_poi_features(xs: np.ndarray, ys: np.ndarray, pois: gpd.GeoDataFrame) -> pd.DataFrame:
    n = len(xs)
    coords = np.column_stack([xs, ys])
    out = {}
    for cat in ("retail", "office", "institutional", "industrial", "hospitality"):
        sub = pois[pois["category"] == cat]
        if len(sub) == 0:
            out[f"poi_{cat}_50m"] = np.zeros(n, dtype=np.int16)
            out[f"poi_{cat}_150m"] = np.zeros(n, dtype=np.int16)
            continue
        px = np.column_stack([sub.geometry.x.to_numpy(), sub.geometry.y.to_numpy()])
        tree = cKDTree(px)
        c50 = np.array([len(x) for x in tree.query_ball_point(coords, r=50.0, workers=4)], dtype=np.int16)
        c150 = np.array([len(x) for x in tree.query_ball_point(coords, r=150.0, workers=4)], dtype=np.int16)
        out[f"poi_{cat}_50m"] = c50
        out[f"poi_{cat}_150m"] = c150
    df = pd.DataFrame(out)
    df["poi_total_150m"] = df[[c for c in df.columns if c.endswith("_150m")]].sum(axis=1).astype(np.int16)
    return df


def _compute_road_features(ms_gdf: gpd.GeoDataFrame, roads: gpd.GeoDataFrame) -> pd.DataFrame:
    """Nearest abutting road width + widest road within 50m (corner-plot sensitivity)."""
    t0 = time.time()
    n = len(ms_gdf)
    pts = gpd.GeoDataFrame({"bldg_id": ms_gdf["bldg_id"].values}, geometry=ms_gdf.geometry.centroid, crs=ms_gdf.crs)
    roads_clean = roads[["highway", "width_m", "width_source", "geometry"]].reset_index(drop=True)

    # Nearest drivable road to building centroid
    joined = gpd.sjoin_nearest(pts, roads_clean, how="left", distance_col="nearest_road_dist_m")
    joined = joined.sort_values(["bldg_id", "nearest_road_dist_m"]).drop_duplicates(subset=["bldg_id"], keep="first")
    joined = joined.set_index("bldg_id").reindex(ms_gdf["bldg_id"].values)

    # Widest road within 50m of centroid (captures arterial corner plots)
    buf50 = gpd.GeoDataFrame({"bldg_id": ms_gdf["bldg_id"].values}, geometry=pts.geometry.buffer(50.0), crs=ms_gdf.crs)
    j50 = gpd.sjoin(buf50, roads_clean[["width_m", "geometry"]], how="left", predicate="intersects")
    max_w50 = j50.groupby("bldg_id")["width_m"].max().reindex(ms_gdf["bldg_id"].values)

    res = pd.DataFrame({
        "nearest_road_dist_m": joined["nearest_road_dist_m"].fillna(250.0).to_numpy(dtype=np.float32),
        "nearest_road_class": joined["highway"].fillna("unclassified").astype(str).to_numpy(),
        "abutting_road_width_m": joined["width_m"].fillna(9.15).to_numpy(dtype=np.float32),
        "road_width_source": joined["width_source"].fillna("highway_class_default").astype(str).to_numpy(),
        "max_road_width_50m": max_w50.fillna(joined["width_m"].fillna(9.15)).to_numpy(dtype=np.float32),
    })
    print(f"  [roads] joined nearest + 50m max road width in {time.time() - t0:.1f}s")
    return res


def _match_osm_ground_truth(
    ms_gdf: gpd.GeoDataFrame,
    osm_bldgs: gpd.GeoDataFrame,
    in_slum: np.ndarray,
    footprint_m2: np.ndarray,
    ghsl_anbh: np.ndarray,
) -> pd.DataFrame:
    """Match Microsoft buildings to overlapping OSM building polygons for ML ground truth."""
    t0 = time.time()
    n = len(ms_gdf)
    osm_clean = osm_bldgs.copy()
    osm_clean["osm_area_m2"] = osm_clean.geometry.area
    osm_clean = osm_clean[
        osm_clean["levels"].notna() | osm_clean["height_m"].notna() | osm_clean["osm_type_cat"].notna()
    ].reset_index(drop=True)

    print(f"  [gt] candidate labeled OSM buildings: {len(osm_clean):,}")
    j = gpd.sjoin(
        ms_gdf[["bldg_id", "footprint_m2", "geometry"]],
        osm_clean[["osm_id", "osm_type_cat", "levels", "height_m", "osm_area_m2", "geometry"]],
        how="inner",
        predicate="intersects",
    )

    gt_floors = np.full(n, np.nan, dtype=np.float32)
    gt_height = np.full(n, np.nan, dtype=np.float32)
    gt_floors_src = np.full(n, "", dtype=object)
    gt_type = np.full(n, None, dtype=object)
    gt_type_src = np.full(n, "", dtype=object)
    gt_iou = np.zeros(n, dtype=np.float32)

    if len(j) > 0:
        ms_g = ms_gdf.geometry.to_numpy()[j["bldg_id"].to_numpy()]
        osm_g = osm_clean.geometry.to_numpy()[j["index_right"].to_numpy()]
        inter_a = shp_area(shp_intersection(ms_g, osm_g))
        union_a = np.maximum(j["footprint_m2"].to_numpy() + j["osm_area_m2"].to_numpy() - inter_a, 1.0)
        min_a = np.maximum(np.minimum(j["footprint_m2"].to_numpy(), j["osm_area_m2"].to_numpy()), 1.0)
        j = j.copy()
        j["inter_a"] = inter_a
        j["iou"] = inter_a / union_a
        j["overlap_ratio"] = inter_a / min_a
        j = j[(j["overlap_ratio"] >= 0.30) | (j["iou"] >= 0.25)].copy()

        # Prefer matches with both height/levels AND high IoU
        j["score"] = j["iou"] + 0.15 * j["levels"].notna().astype(float) + 0.10 * j["osm_type_cat"].notna().astype(float)
        best = j.sort_values(["bldg_id", "score"], ascending=[True, False]).drop_duplicates("bldg_id", keep="first")

        ids = best["bldg_id"].to_numpy()
        gt_iou[ids] = best["iou"].to_numpy(dtype=np.float32)

        lv = best["levels"].to_numpy(dtype=np.float64)
        ht = best["height_m"].to_numpy(dtype=np.float64)
        for k, bid in enumerate(ids):
            if np.isfinite(ht[k]) and ht[k] >= 2.0:
                gt_height[bid] = float(ht[k])
            if np.isfinite(lv[k]) and 1.0 <= lv[k] <= 90.0:
                gt_floors[bid] = float(lv[k])
                gt_floors_src[bid] = "osm_levels"
            elif np.isfinite(ht[k]) and ht[k] >= 2.0:
                gt_floors[bid] = float(np.clip(round(ht[k] / 3.2), 1.0, 90.0))
                gt_floors_src[bid] = "osm_height_est"

        tp = best["osm_type_cat"].to_numpy()
        for k, bid in enumerate(ids):
            if pd.notna(tp[k]):
                gt_type[bid] = str(tp[k])
                gt_type_src[bid] = "osm_tag"

    # Also label clear informal slum structures (including small shacks & merged slum blobs)
    informal_mask = (
        pd.isna(gt_type)
        & in_slum
        & ((footprint_m2 < 200.0) | (footprint_m2 >= 1000.0) | (ghsl_anbh < 10.0))
    )
    gt_type[informal_mask] = "residential_informal"
    gt_type_src[informal_mask] = "slum_overlay"

    print(
        f"  [gt] matched in {time.time() - t0:.1f}s: "
        f"floors={int(np.isfinite(gt_floors).sum()):,} "
        f"(osm_levels={int((gt_floors_src == 'osm_levels').sum()):,}, "
        f"osm_height={int((gt_floors_src == 'osm_height_est').sum()):,}), "
        f"osm_typed={int((gt_type_src == 'osm_tag').sum()):,}, "
        f"slum_informal={int((gt_type_src == 'slum_overlay').sum()):,}"
    )

    return pd.DataFrame({
        "gt_floors": gt_floors,
        "gt_height_m": gt_height,
        "gt_floors_source": gt_floors_src,
        "gt_type": gt_type,
        "gt_type_source": gt_type_src,
        "gt_match_iou": gt_iou,
    })


def build_features() -> dict[str, Any]:
    t_all = time.time()
    print("=== Loading ingested Mumbai layers ===")
    ms_raw = gpd.read_parquet(PROC_DIR / "ms_buildings_mumbai.parquet").reset_index(drop=True)
    wards = gpd.read_parquet(PROC_DIR / "bmc_wards.parquet")
    slums = gpd.read_parquet(PROC_DIR / "bmc_slums.parquet")
    osm_bldgs = gpd.read_parquet(PROC_DIR / "osm_buildings.parquet")
    osm_roads = gpd.read_parquet(PROC_DIR / "osm_roads.parquet")
    osm_lu = gpd.read_parquet(PROC_DIR / "osm_landuse.parquet")
    osm_pois = gpd.read_parquet(PROC_DIR / "osm_pois.parquet")
    osm_transit = gpd.read_parquet(PROC_DIR / "osm_transit.parquet")

    # Conflate: keep all MS footprints + append non-overlapping inside-BMC OSM gap-fill polygons
    t_conf = time.time()
    bmc_union = wards.geometry.union_all()
    osm_in = osm_bldgs.copy()
    osm_in["osm_area_m2"] = osm_in.geometry.area
    osm_in = osm_in[(osm_in["osm_area_m2"] >= 5.0) & osm_in.geometry.centroid.within(bmc_union)].reset_index(drop=True)
    ov = gpd.sjoin(
        osm_in[["osm_id", "osm_area_m2", "geometry"]],
        ms_raw[["bldg_id", "geometry"]],
        how="inner",
        predicate="intersects",
    )
    overlap_frac = np.zeros(len(osm_in), dtype=np.float32)
    if len(ov) > 0:
        og = osm_in.geometry.to_numpy()[ov.index.to_numpy()]
        mg = ms_raw.geometry.to_numpy()[ov["index_right"].to_numpy()]
        ia = shp_area(shp_intersection(og, mg))
        tmp_ov = pd.DataFrame({"idx": ov.index.to_numpy(), "ia": ia})
        ia_sum = tmp_ov.groupby("idx")["ia"].sum()
        ix = ia_sum.index.to_numpy()
        overlap_frac[ix] = ia_sum.to_numpy() / np.maximum(osm_in["osm_area_m2"].to_numpy()[ix], 1.0)
    osm_gap = osm_in[overlap_frac < 0.20].reset_index(drop=True)
    print(f"  [conflate] MS={len(ms_raw):,} + OSM gap-fill={len(osm_gap):,} (from {len(osm_in):,} BMC OSM) in {time.time() - t_conf:.1f}s")

    ms_part = gpd.GeoDataFrame(
        {
            "footprint_source": "microsoft",
            "ms_height_m": ms_raw["ms_height_m"].to_numpy(dtype=np.float32),
            "ms_confidence": ms_raw["ms_confidence"].to_numpy(dtype=np.float32),
        },
        geometry=ms_raw.geometry,
        crs=UTM_MUMBAI,
    )
    osm_part = gpd.GeoDataFrame(
        {
            "footprint_source": "osm_gapfill",
            "ms_height_m": np.full(len(osm_gap), np.nan, dtype=np.float32),
            "ms_confidence": np.full(len(osm_gap), np.nan, dtype=np.float32),
        },
        geometry=osm_gap.geometry,
        crs=UTM_MUMBAI,
    )
    ms = pd.concat([ms_part, osm_part], ignore_index=True)
    ms = gpd.GeoDataFrame(ms, geometry="geometry", crs=UTM_MUMBAI)
    ms["bldg_id"] = np.arange(len(ms), dtype=np.int32)
    ms["footprint_m2"] = ms.geometry.area.astype(np.float32)
    ms.to_parquet(PROC_DIR / "mumbai_buildings_conflated.parquet", index=False)

    geoms = ms.geometry.to_numpy()
    centroids = ms.geometry.centroid
    xs = centroids.x.to_numpy(dtype=np.float64)
    ys = centroids.y.to_numpy(dtype=np.float64)
    print(f"  Conflated Greater Mumbai buildings: {len(ms):,}")

    # 1. Morphology
    morph = _compute_morphology(geoms)

    # 2. Local context
    ctx = _compute_neighborhood_context(xs, ys, morph["footprint_m2"].to_numpy())

    # 3. Voronoi parcel proxy
    plot_area_proxy = _compute_voronoi_plot_proxy(xs, ys, geoms, morph["footprint_m2"].to_numpy(), max_radius_m=30.0)
    ground_cov = np.clip(morph["footprint_m2"].to_numpy() / np.maximum(plot_area_proxy, 1.0), 0.01, 1.0).astype(np.float32)

    # 4. GHSL sampling
    ghsl = _sample_ghsl_rasters(xs, ys)

    # 5. Ward join
    pts_gdf = gpd.GeoDataFrame({"bldg_id": ms["bldg_id"].values}, geometry=centroids, crs=UTM_MUMBAI)
    w_join = gpd.sjoin(pts_gdf, wards[["ward", "is_island_city", "geometry"]], how="left", predicate="intersects")
    w_join = w_join.drop_duplicates("bldg_id", keep="first").set_index("bldg_id").reindex(ms["bldg_id"].values)
    # Fallback nearest ward for shoreline edge polygons
    missing_w = w_join["ward"].isna()
    if missing_w.any():
        miss_ids = ms.loc[missing_w.values, "bldg_id"].values
        miss_pts = pts_gdf[pts_gdf["bldg_id"].isin(miss_ids)]
        wn = gpd.sjoin_nearest(miss_pts, wards[["ward", "is_island_city", "geometry"]], how="left")
        wn = wn.drop_duplicates("bldg_id", keep="first").set_index("bldg_id")
        w_join.loc[miss_ids, "ward"] = wn["ward"]
        w_join.loc[miss_ids, "is_island_city"] = wn["is_island_city"]

    # 6. Slum overlap fraction
    slum_j = gpd.sjoin(ms[["bldg_id", "footprint_m2", "geometry"]], slums[["geometry"]], how="inner", predicate="intersects")
    slum_frac = np.zeros(len(ms), dtype=np.float32)
    if len(slum_j) > 0:
        sg = slums.geometry.to_numpy()[slum_j["index_right"].to_numpy()]
        mg = geoms[slum_j["bldg_id"].to_numpy()]
        ia = shp_area(shp_intersection(mg, sg))
        tmp = pd.DataFrame({"bldg_id": slum_j["bldg_id"].to_numpy(), "ia": ia})
        ia_sum = tmp.groupby("bldg_id")["ia"].sum()
        idx_s = ia_sum.index.to_numpy()
        slum_frac[idx_s] = np.clip(ia_sum.to_numpy() / np.maximum(morph["footprint_m2"].to_numpy()[idx_s], 1.0), 0.0, 1.0)
    in_slum = slum_frac >= 0.25

    # 7. Landuse join (prioritize specific non-generic categories if overlapping)
    lu_priority = {
        "airport_port": 7,
        "industrial": 6,
        "commercial": 5,
        "institutional": 4,
        "green_ndz": 3,
        "water": 2,
        "residential": 1,
    }
    osm_lu = osm_lu.copy()
    osm_lu["prio"] = osm_lu["landuse_cat"].map(lu_priority).fillna(0)
    lu_j = gpd.sjoin(pts_gdf, osm_lu[["landuse_cat", "prio", "geometry"]], how="left", predicate="intersects")
    lu_j = lu_j.sort_values(["bldg_id", "prio"], ascending=[True, False]).drop_duplicates("bldg_id", keep="first")
    lu_j = lu_j.set_index("bldg_id").reindex(ms["bldg_id"].values)
    osm_landuse_cat = lu_j["landuse_cat"].fillna("unknown").astype(str).to_numpy()

    # 8. Road features
    road_df = _compute_road_features(ms, osm_roads)

    # 9. POIs
    poi_df = _compute_poi_features(xs, ys, osm_pois)

    # 10. Transit & CBD distances
    tr_xy = np.column_stack([osm_transit.geometry.x.to_numpy(), osm_transit.geometry.y.to_numpy()])
    tr_tree = cKDTree(tr_xy)
    dist_transit, _ = tr_tree.query(np.column_stack([xs, ys]), k=1, workers=4)

    tf_wgs_utm = Transformer.from_crs(WGS84, UTM_MUMBAI, always_xy=True)
    cbd_cols = {}
    for name, (lat, lon) in MUMBAI_CBDS.items():
        cx, cy = tf_wgs_utm.transform(lon, lat)
        cbd_cols[f"dist_{name.lower()}_km"] = (np.hypot(xs - cx, ys - cy) / 1000.0).astype(np.float32)
    cbd_df = pd.DataFrame(cbd_cols)
    cbd_df["dist_nearest_cbd_km"] = cbd_df.min(axis=1).astype(np.float32)

    # 11. OSM ground truth match
    gt_df = _match_osm_ground_truth(
        ms, osm_bldgs, in_slum, morph["footprint_m2"].to_numpy(), ghsl["ghsl_anbh"].to_numpy()
    )

    # Assemble GeoDataFrame/DataFrame (save centroids x/y + geometry in parquet)
    feat = pd.concat(
        [
            pd.DataFrame({
                "bldg_id": ms["bldg_id"].to_numpy(dtype=np.int32),
                "footprint_source": ms["footprint_source"].astype(str).to_numpy(),
                "x_utm": xs.astype(np.float32),
                "y_utm": ys.astype(np.float32),
                "ms_height_m": ms["ms_height_m"].to_numpy(dtype=np.float32),
                "ms_confidence": ms["ms_confidence"].to_numpy(dtype=np.float32),
                "ward": w_join["ward"].astype(str).to_numpy(),
                "is_island_city": w_join["is_island_city"].fillna(False).to_numpy(dtype=bool),
                "plot_area_proxy_m2": plot_area_proxy,
                "ground_coverage": ground_cov,
                "slum_overlap_frac": slum_frac,
                "in_slum_cluster": in_slum,
                "osm_landuse_cat": osm_landuse_cat,
                "dist_transit_m": dist_transit.astype(np.float32),
            }),
            morph,
            ctx,
            ghsl,
            road_df,
            poi_df,
            cbd_df,
            gt_df,
        ],
        axis=1,
    )

    # Store lon/lat too for web/plotting convenience
    tr_back = Transformer.from_crs(UTM_MUMBAI, WGS84, always_xy=True)
    lons, lats = tr_back.transform(xs, ys)
    feat["lon"] = lons.astype(np.float32)
    feat["lat"] = lats.astype(np.float32)

    # Coverage audit vs GHSL
    audit = _compute_ghsl_coverage_audit(wards, slums, feat, pts_gdf)
    out_audit = PROC_DIR / "ms_coverage_audit.json"
    out_audit.write_text(json.dumps(audit, indent=2))
    print(f"  [audit] MS/GHSL ratio citywide={audit['city_ms_to_ghsl_ratio']:.3f}, "
          f"slum={audit['slum_ms_to_ghsl_ratio']:.3f}, non-slum={audit['nonslum_ms_to_ghsl_ratio']:.3f}")

    # Save tabular features parquet (fast for ML/analytics)
    out_feat = PROC_DIR / "mumbai_buildings_features.parquet"
    feat.to_parquet(out_feat, index=False)
    print(f"  Saved {out_feat} ({len(feat):,} rows, {feat.shape[1]} cols) in {time.time() - t_all:.1f}s")

    return {
        "rows": int(len(feat)),
        "cols": int(feat.shape[1]),
        "elapsed_s": round(time.time() - t_all, 1),
        "ms_coverage_audit": audit,
        "gt_floors_count": int(feat["gt_floors"].notna().sum()),
        "gt_osm_typed_count": int((feat["gt_type_source"] == "osm_tag").sum()),
        "gt_slum_informal_count": int((feat["gt_type_source"] == "slum_overlay").sum()),
        "road_width_source_counts": feat["road_width_source"].value_counts().to_dict(),
    }


def main() -> None:
    stats = build_features()
    (PROC_DIR / "feature_stats.json").write_text(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
