"""Ingest real geospatial datasets for Greater Mumbai (FSIAtlas).

Sources:
1. Microsoft GlobalMLBuildingFootprints (2026-11-12 release, India quadkey 123300311)
2. DataMeet BMC 24 Administrative Wards & Slum Clusters GeoJSON
3. EU JRC GHSL R2023A 100m rasters (local tile R7_C26 clipped to Mumbai)
4. OpenStreetMap India PBF (local single-pass extraction for Mumbai bbox)
"""

from __future__ import annotations

import csv
import gzip
import io
import json
import re
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import geopandas as gpd
import numpy as np
import osmium
import pandas as pd
import rasterio
import requests
from pyproj import Transformer
from rasterio.mask import mask as rio_mask
from rasterio.windows import from_bounds
from shapely.geometry import LineString, Point, Polygon, box, shape
from shapely.ops import unary_union
from shapely.validation import make_valid

from fsiatlas.config import (
    BMC_SLUMS_URL,
    BMC_WARDS_URL,
    DRIVABLE_HIGHWAYS,
    GHSL_CLIP_DIR,
    GHSL_RAW_DIR,
    GHSL_TILE_FILES,
    ISLAND_CITY_WARDS,
    MOLLWEIDE,
    MS_MANIFEST_URL,
    MS_MUMBAI_FALLBACK_URL,
    MS_MUMBAI_QUADKEY,
    MUMBAI_BBOX_WGS84,
    OSM_HIGHWAY_WIDTH_M,
    OSM_INDIA_PBF,
    PROC_DIR,
    RAW_DIR,
    UTM_MUMBAI,
    WGS84,
    ensure_dirs,
)

NUM_RE = re.compile(r"(\d+(?:\.\d+)?)")


def _download_file(url: str, dst: Path, timeout: int = 120) -> Path:
    if dst.exists() and dst.stat().st_size > 0:
        print(f"  [cache] {dst.name} ({dst.stat().st_size / 1e6:.2f} MB)")
        return dst
    print(f"  [download] {url} -> {dst.name}")
    headers = {"User-Agent": "FSIAtlas-Research/0.1"}
    with requests.get(url, stream=True, timeout=timeout, headers=headers) as r:
        r.raise_for_status()
        tmp = dst.with_suffix(dst.suffix + ".part")
        with open(tmp, "wb") as f:
            for chunk in r.iter_content(chunk_size=1024 * 1024):
                if chunk:
                    f.write(chunk)
        tmp.rename(dst)
    print(f"  [done] {dst.name} ({dst.stat().st_size / 1e6:.2f} MB)")
    return dst


def parse_height_m(val: str | None) -> float | None:
    if not val:
        return None
    s = str(val).strip().lower().replace(",", ".")
    m = NUM_RE.search(s)
    if not m:
        return None
    num = float(m.group(1))
    if "ft" in s or "'" in s:
        num *= 0.3048
    elif "cm" in s:
        num /= 100.0
    if 1.5 <= num <= 450.0:
        return num
    return None


def parse_levels(val: str | None) -> float | None:
    if not val:
        return None
    s = str(val).strip().lower()
    m = NUM_RE.search(s)
    if not m:
        return None
    num = float(m.group(1))
    if 0.5 <= num <= 120.0:
        return num
    return None


def parse_road_width_m(tags: dict[str, str], highway: str) -> tuple[float, str]:
    w_raw = tags.get("width") or tags.get("est_width")
    if w_raw:
        s = str(w_raw).strip().lower().replace(",", ".")
        m = NUM_RE.search(s)
        if m:
            w = float(m.group(1))
            if "ft" in s or "'" in s:
                w *= 0.3048
            w = max(3.0, min(60.0, w))
            return w, "osm_width"
    lanes_raw = tags.get("lanes")
    if lanes_raw:
        m = NUM_RE.search(str(lanes_raw))
        if m:
            lanes = float(m.group(1))
            if 1.0 <= lanes <= 12.0:
                return max(4.5, min(50.0, lanes * 3.5 + 3.0)), "osm_lanes"
    return OSM_HIGHWAY_WIDTH_M.get(highway, 9.15), "highway_class_default"


def classify_osm_building(tags: dict[str, str]) -> str | None:
    """Map explicit OSM functional tags to one of the 4 formal typology classes.

    Returns None when a building is only generically tagged (e.g., building=yes
    without amenity/shop/office/industrial).
    """
    b = (tags.get("building") or "").strip().lower()
    am = (tags.get("amenity") or "").strip().lower()
    sh = (tags.get("shop") or "").strip().lower()
    of = (tags.get("office") or "").strip().lower()
    ind = (tags.get("industrial") or "").strip().lower()
    hc = (tags.get("healthcare") or "").strip().lower()
    tr = (tags.get("tourism") or "").strip().lower()
    cr = (tags.get("craft") or "").strip().lower()

    # Institutional / Public
    if b in {
        "school", "university", "college", "kindergarten", "hospital", "clinic",
        "public", "civic", "government", "church", "mosque", "temple", "cathedral",
        "chapel", "shrine", "synagogue", "library", "museum", "fire_station",
        "police", "train_station", "transportation", "stadium", "sports_hall",
        "auditorium", "community_centre", "military", "barracks",
    } or am in {
        "school", "university", "college", "kindergarten", "hospital", "clinic",
        "doctors", "pharmacy", "place_of_worship", "library", "police",
        "fire_station", "townhall", "courthouse", "post_office", "community_centre",
        "social_facility", "public_building", "bus_station",
    } or hc:
        return "institutional_public"

    # Industrial / Warehouse
    if b in {
        "industrial", "warehouse", "factory", "manufacture", "hangar", "barn",
        "shed", "storage_tank", "silo", "service", "transformer_tower", "digester",
    } or ind or cr in {"factory", "industrial", "metal_construction", "carpenter"}:
        return "industrial_warehouse"

    # Commercial / Office / Retail / Hospitality
    if b in {
        "commercial", "office", "retail", "supermarket", "kiosk", "mall",
        "hotel", "motel", "bank", "restaurant", "marketplace", "shop",
    } or of or sh or tr in {"hotel", "motel", "guest_house", "hostel", "resort"} or am in {
        "bank", "atm", "restaurant", "cafe", "fast_food", "food_court", "bar",
        "pub", "marketplace", "cinema", "theatre", "fuel", "car_wash",
        "car_rental", "bureau_de_change", "conference_centre",
    }:
        return "commercial_office_retail"

    # Formal Residential
    if b in {
        "apartments", "residential", "house", "detached", "semidetached_house",
        "terrace", "dormitory", "bungalow", "villa", "flats", "flat",
        "tower", "condominium", "townhouse", "hut", "cabin", "static_caravan",
    }:
        return "residential_formal"

    return None


def classify_poi(tags: dict[str, str]) -> str | None:
    am = (tags.get("amenity") or "").strip().lower()
    sh = (tags.get("shop") or "").strip().lower()
    of = (tags.get("office") or "").strip().lower()
    ind = (tags.get("industrial") or "").strip().lower()
    hc = (tags.get("healthcare") or "").strip().lower()
    tr = (tags.get("tourism") or "").strip().lower()
    cr = (tags.get("craft") or "").strip().lower()

    if am in {
        "school", "university", "college", "kindergarten", "hospital", "clinic",
        "place_of_worship", "library", "police", "fire_station", "townhall",
        "courthouse", "post_office", "community_centre", "public_building",
    } or hc:
        return "institutional"
    if ind or cr:
        return "industrial"
    if of:
        return "office"
    if sh or am in {"bank", "restaurant", "cafe", "fast_food", "marketplace", "cinema", "fuel", "pharmacy"}:
        return "retail"
    if tr in {"hotel", "motel", "guest_house", "hostel"}:
        return "hospitality"
    return None


def classify_landuse(tags: dict[str, str]) -> str | None:
    lu = (tags.get("landuse") or "").strip().lower()
    leis = (tags.get("leisure") or "").strip().lower()
    nat = (tags.get("natural") or "").strip().lower()
    aero = (tags.get("aeroway") or "").strip().lower()
    am = (tags.get("amenity") or "").strip().lower()

    if aero in {"aerodrome", "runway", "taxiway", "apron", "terminal"} or lu == "port":
        return "airport_port"
    if lu in {"forest", "conservation", "meadow", "grass", "recreation_ground", "cemetery", "farmland", "orchard"} or leis in {
        "park", "nature_reserve", "garden", "golf_course", "playground", "pitch", "stadium",
    } or nat in {"wood", "forest", "wetland", "mangrove", "water", "beach", "scrub"}:
        if nat == "water":
            return "water"
        return "green_ndz"
    if lu == "commercial" or lu == "retail":
        return "commercial"
    if lu in {"industrial", "quarry", "depot", "garages", "railway"}:
        return "industrial"
    if lu in {"institutional", "education", "religious", "military"} or am in {
        "university", "college", "school", "hospital",
    }:
        return "institutional"
    if lu == "residential":
        return "residential"
    return None


def ingest_bmc_boundaries() -> tuple[gpd.GeoDataFrame, gpd.GeoDataFrame, dict[str, Any]]:
    print("\n=== [1/4] Ingesting BMC Wards & Slum Clusters ===")
    wards_raw = _download_file(BMC_WARDS_URL, RAW_DIR / "BMC_Wards.geojson")
    slums_raw = _download_file(BMC_SLUMS_URL, RAW_DIR / "slumClusters.geojson")

    wards = gpd.read_file(wards_raw)
    if wards.crs is None:
        wards = wards.set_crs(WGS84)
    wards = wards.to_crs(UTM_MUMBAI)
    wards["geometry"] = wards["geometry"].apply(make_valid)
    wards["ward"] = wards["name"].astype(str).str.strip()
    wards["is_island_city"] = wards["ward"].isin(ISLAND_CITY_WARDS)
    wards["ward_area_km2"] = wards.geometry.area / 1e6
    wards = wards[["ward", "is_island_city", "ward_area_km2", "geometry"]].sort_values("ward").reset_index(drop=True)
    wards.to_parquet(PROC_DIR / "bmc_wards.parquet", index=False)

    slums = gpd.read_file(slums_raw)
    if slums.crs is None:
        slums = slums.set_crs(WGS84)
    slums = slums.to_crs(UTM_MUMBAI)
    slums["geometry"] = slums["geometry"].apply(make_valid)
    slums = slums[~slums.geometry.is_empty].copy()
    slums["slum_area_m2"] = slums.geometry.area
    slums = slums.reset_index(drop=True)
    slums.to_parquet(PROC_DIR / "bmc_slums.parquet", index=False)

    info = {
        "bmc_wards_count": int(len(wards)),
        "island_city_wards": int(wards["is_island_city"].sum()),
        "suburb_wards": int((~wards["is_island_city"]).sum()),
        "total_ward_area_km2": round(float(wards["ward_area_km2"].sum()), 2),
        "slum_cluster_polygons": int(len(slums)),
        "total_slum_area_km2": round(float(slums["slum_area_m2"].sum() / 1e6), 2),
    }
    print("  BMC Wards:", info)
    return wards, slums, info


def _resolve_ms_tile_url() -> str:
    try:
        r = requests.get(MS_MANIFEST_URL, timeout=30, headers={"User-Agent": "FSIAtlas-Research/0.1"})
        if r.ok:
            for row in csv.DictReader(io.StringIO(r.text)):
                if row.get("Location") == "India" and row.get("QuadKey") == MS_MUMBAI_QUADKEY:
                    return row["Url"]
    except Exception as exc:
        print(f"  [warn] manifest resolve failed ({exc}); using fallback URL")
    return MS_MUMBAI_FALLBACK_URL


def ingest_microsoft_buildings(wards_utm: gpd.GeoDataFrame) -> dict[str, Any]:
    print("\n=== [2/4] Ingesting Microsoft GlobalMLBuildingFootprints (tile 123300311) ===")
    url = _resolve_ms_tile_url()
    gz_path = _download_file(url, RAW_DIR / f"ms_india_{MS_MUMBAI_QUADKEY}.csv.gz", timeout=180)

    # Transform BMC union boundary to WGS84 for fast pre-filter
    wards_wgs = wards_utm.to_crs(WGS84)
    bmc_union_wgs = unary_union(wards_wgs.geometry)
    minx, miny, maxx, maxy = bmc_union_wgs.bounds
    from shapely.prepared import prep
    bmc_prep = prep(bmc_union_wgs)

    geoms = []
    heights = []
    confs = []
    tile_total = 0
    tile_height_nonnull = 0
    tile_conf_nonnull = 0
    inside_height_nonnull = 0
    inside_conf_nonnull = 0

    t0 = time.time()
    with gzip.open(gz_path, "rt", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            tile_total += 1
            feat = json.loads(line)
            props = feat.get("properties") or {}
            h = props.get("height")
            c = props.get("confidence")
            h_valid = h is not None and isinstance(h, (int, float)) and h > 0
            c_valid = c is not None and isinstance(c, (int, float)) and c > 0
            if h_valid:
                tile_height_nonnull += 1
            if c_valid:
                tile_conf_nonnull += 1

            geom_dict = feat.get("geometry")
            if not geom_dict:
                continue
            # Ultra-fast bbox pre-check on first ring coordinate
            coords = geom_dict.get("coordinates")
            if not coords or not coords[0]:
                continue
            x0, y0 = coords[0][0][0], coords[0][0][1]
            if not (minx - 0.01 <= x0 <= maxx + 0.01 and miny - 0.01 <= y0 <= maxy + 0.01):
                continue

            geom = shape(geom_dict)
            if not geom.is_valid:
                geom = make_valid(geom)
            if geom.geom_type != "Polygon":
                polys = [p for p in getattr(geom, "geoms", []) if p.geom_type == "Polygon"]
                if not polys:
                    continue
                geom = max(polys, key=lambda p: p.area)
            if bmc_prep.intersects(geom.centroid):
                geoms.append(geom)
                heights.append(float(h) if h_valid else np.nan)
                confs.append(float(c) if c_valid else np.nan)
                if h_valid:
                    inside_height_nonnull += 1
                if c_valid:
                    inside_conf_nonnull += 1

    print(f"  Parsed {tile_total:,} tile features in {time.time() - t0:.1f}s -> {len(geoms):,} inside BMC")

    gdf = gpd.GeoDataFrame(
        {
            "bldg_id": np.arange(len(geoms), dtype=np.int32),
            "ms_height_m": np.array(heights, dtype=np.float32),
            "ms_confidence": np.array(confs, dtype=np.float32),
        },
        geometry=geoms,
        crs=WGS84,
    ).to_crs(UTM_MUMBAI)
    gdf["footprint_m2"] = gdf.geometry.area.astype(np.float32)
    gdf = gdf[gdf["footprint_m2"] >= 5.0].reset_index(drop=True)
    gdf["bldg_id"] = np.arange(len(gdf), dtype=np.int32)
    gdf.to_parquet(PROC_DIR / "ms_buildings_mumbai.parquet", index=False)

    n = max(len(geoms), 1)
    info = {
        "quadkey": MS_MUMBAI_QUADKEY,
        "source_url": url,
        "tile_gz_mb": round(gz_path.stat().st_size / 1e6, 2),
        "tile_total_buildings": int(tile_total),
        "tile_height_nonnull": int(tile_height_nonnull),
        "tile_height_pct": round(100.0 * tile_height_nonnull / max(tile_total, 1), 3),
        "tile_conf_nonnull": int(tile_conf_nonnull),
        "tile_conf_pct": round(100.0 * tile_conf_nonnull / max(tile_total, 1), 3),
        "bmc_buildings_raw": int(len(geoms)),
        "bmc_buildings_kept": int(len(gdf)),
        "bmc_height_nonnull": int(inside_height_nonnull),
        "bmc_height_pct": round(100.0 * inside_height_nonnull / n, 3),
        "bmc_conf_nonnull": int(inside_conf_nonnull),
        "bmc_conf_pct": round(100.0 * inside_conf_nonnull / n, 3),
        "bmc_total_footprint_km2": round(float(gdf["footprint_m2"].sum() / 1e6), 3),
        "bmc_median_footprint_m2": round(float(gdf["footprint_m2"].median()), 2),
        "bmc_p95_footprint_m2": round(float(gdf["footprint_m2"].quantile(0.95)), 2),
    }
    print("  Microsoft Mumbai Stats:", json.dumps(info, indent=2))
    return info


def ingest_ghsl_clipped() -> dict[str, Any]:
    print("\n=== [3/4] Clipping GHSL R2023A 100m Rasters (tile R7_C26) to Mumbai ===")
    min_lon, min_lat, max_lon, max_lat = MUMBAI_BBOX_WGS84
    tr = Transformer.from_crs(WGS84, MOLLWEIDE, always_xy=True)
    xs, ys = [], []
    for lo in (min_lon - 0.03, max_lon + 0.03):
        for la in (min_lat - 0.03, max_lat + 0.03):
            x, y = tr.transform(lo, la)
            xs.append(x)
            ys.append(y)
    moll_bounds = (min(xs), min(ys), max(xs), max(ys))

    stats = {}
    for key, base in GHSL_TILE_FILES.items():
        zip_path = GHSL_RAW_DIR / f"{base}.zip"
        tif_name = f"{base}.tif"
        out_path = GHSL_CLIP_DIR / f"{key}.tif"
        with rasterio.open(f"zip://{zip_path}!/{tif_name}") as src:
            win = from_bounds(*moll_bounds, transform=src.transform)
            win = win.round_offsets().round_lengths()
            data = src.read(1, window=win)
            transform = src.window_transform(win)
            profile = src.profile.copy()
            profile.update(
                driver="GTiff",
                height=data.shape[0],
                width=data.shape[1],
                transform=transform,
                compress="deflate",
                count=1,
            )
            with rasterio.open(out_path, "w", **profile) as dst:
                dst.write(data, 1)
            valid = data[data != src.nodata] if src.nodata is not None else data.ravel()
            pos = valid[valid > 0]
            stats[key] = {
                "shape": list(data.shape),
                "nodata": float(src.nodata) if src.nodata is not None else None,
                "pos_pixels": int(pos.size),
                "sum": round(float(pos.sum()), 2) if pos.size else 0.0,
                "max": round(float(pos.max()), 2) if pos.size else 0.0,
                "mean_pos": round(float(pos.mean()), 2) if pos.size else 0.0,
            }
            print(f"  [ghsl] {key:14s}: shape={data.shape} pos_px={pos.size:,} sum={stats[key]['sum']:,.1f} max={stats[key]['max']:,.1f}")
    return stats


def ingest_osm_mumbai() -> dict[str, Any]:
    print("\n=== [4/4] Single-pass OSM extraction for Greater Mumbai ===")
    min_lon, min_lat, max_lon, max_lat = MUMBAI_BBOX_WGS84
    t0 = time.time()

    bldg_rows: list[dict[str, Any]] = []
    road_rows: list[dict[str, Any]] = []
    lu_rows: list[dict[str, Any]] = []
    poi_rows: list[dict[str, Any]] = []
    transit_rows: list[dict[str, Any]] = []

    bldg_out = PROC_DIR / "osm_buildings.parquet"
    road_out = PROC_DIR / "osm_roads.parquet"
    lu_out = PROC_DIR / "osm_landuse.parquet"
    poi_out = PROC_DIR / "osm_pois.parquet"
    transit_out = PROC_DIR / "osm_transit.parquet"

    if all(p.exists() for p in (bldg_out, road_out, lu_out, poi_out, transit_out)):
        print("  [cache] OSM parquet layers already exist")
        return {
            "osm_buildings": len(gpd.read_parquet(bldg_out)),
            "osm_roads": len(gpd.read_parquet(road_out)),
            "osm_landuse": len(gpd.read_parquet(lu_out)),
            "osm_pois": len(gpd.read_parquet(poi_out)),
            "osm_transit": len(gpd.read_parquet(transit_out)),
            "cached": True,
        }

    keys = (
        "building", "building:levels", "height", "highway", "landuse",
        "amenity", "shop", "office", "industrial", "craft", "healthcare",
        "tourism", "leisure", "railway", "natural", "aeroway", "public_transport",
    )

    fp = (
        osmium.FileProcessor(str(OSM_INDIA_PBF))
        .with_locations("flex_mem")
        .with_filter(osmium.filter.EmptyTagFilter())
        .with_filter(osmium.filter.KeyFilter(*keys))
    )

    for obj in fp:
        if obj.is_node():
            loc = obj.location
            if not loc.valid():
                continue
            lat, lon = loc.lat, loc.lon
            if not (min_lon <= lon <= max_lon and min_lat <= lat <= max_lat):
                continue
            t = obj.tags
            rw = t.get("railway")
            pt = t.get("public_transport")
            if rw in {"station", "halt", "subway_entrance"} or (pt == "station" and rw != "stop"):
                transit_rows.append({
                    "osm_id": f"n{obj.id}",
                    "name": t.get("name", ""),
                    "mode": rw or pt or "station",
                    "geometry": Point(lon, lat),
                })
            if any(k in t for k in ("amenity", "shop", "office", "industrial", "craft", "healthcare", "tourism")):
                td = dict(t)
                cat = classify_poi(td)
                if cat:
                    poi_rows.append({
                        "osm_id": f"n{obj.id}",
                        "category": cat,
                        "name": t.get("name", ""),
                        "geometry": Point(lon, lat),
                    })
            continue

        if not obj.is_way():
            continue

        # Ultra-fast bbox rejection on first node before reading tags or building coords
        it = iter(obj.nodes)
        nd0 = next(it, None)
        if nd0 is None or not nd0.location.valid():
            continue
        lon0, lat0 = nd0.location.lon, nd0.location.lat
        if not (min_lon - 0.02 <= lon0 <= max_lon + 0.02 and min_lat - 0.02 <= lat0 <= max_lat + 0.02):
            continue

        pts = [(lon0, lat0)]
        for nd in it:
            if nd.location.valid():
                pts.append((nd.location.lon, nd.location.lat))
        if len(pts) < 2:
            continue

        t = obj.tags
        td = dict(t)

        # Roads
        hw = td.get("highway")
        if hw and hw in DRIVABLE_HIGHWAYS:
            w_m, w_src = parse_road_width_m(td, hw)
            road_rows.append({
                "osm_id": f"w{obj.id}",
                "highway": hw,
                "name": td.get("name", ""),
                "width_m": w_m,
                "width_source": w_src,
                "geometry": LineString(pts),
            })

        # Closed polygons (buildings & landuse)
        is_closed = len(pts) >= 4 and pts[0] == pts[-1]
        if is_closed and "building" in td:
            try:
                poly = Polygon(pts)
                if not poly.is_valid:
                    poly = make_valid(poly)
                if poly.geom_type != "Polygon":
                    polys = [p for p in getattr(poly, "geoms", []) if p.geom_type == "Polygon"]
                    if not polys:
                        continue
                    poly = max(polys, key=lambda p: p.area)
                levels = parse_levels(td.get("building:levels"))
                height_m = parse_height_m(td.get("height"))
                b_cat = classify_osm_building(td)
                bldg_rows.append({
                    "osm_id": f"w{obj.id}",
                    "building": td.get("building", ""),
                    "osm_type_cat": b_cat,
                    "levels": levels,
                    "height_m": height_m,
                    "name": td.get("name", ""),
                    "geometry": poly,
                })
                # Also record functional buildings as POI centroids for neighborhood density
                poi_cat = classify_poi(td)
                if poi_cat:
                    poi_rows.append({
                        "osm_id": f"w{obj.id}",
                        "category": poi_cat,
                        "name": td.get("name", ""),
                        "geometry": poly.centroid,
                    })
            except Exception:
                pass
        elif is_closed and any(k in td for k in ("landuse", "leisure", "natural", "aeroway", "amenity")):
            lu_cat = classify_landuse(td)
            if lu_cat:
                try:
                    poly = Polygon(pts)
                    if not poly.is_valid:
                        poly = make_valid(poly)
                    if poly.geom_type == "Polygon" and poly.area > 1e-9:
                        lu_rows.append({
                            "osm_id": f"w{obj.id}",
                            "landuse_cat": lu_cat,
                            "name": td.get("name", ""),
                            "geometry": poly,
                        })
                except Exception:
                    pass

    elapsed = time.time() - t0
    print(f"  OSM PBF single pass completed in {elapsed:.1f}s")

    bldg_gdf = gpd.GeoDataFrame(bldg_rows, crs=WGS84).to_crs(UTM_MUMBAI)
    road_gdf = gpd.GeoDataFrame(road_rows, crs=WGS84).to_crs(UTM_MUMBAI)
    lu_gdf = gpd.GeoDataFrame(lu_rows, crs=WGS84).to_crs(UTM_MUMBAI)
    poi_gdf = gpd.GeoDataFrame(poi_rows, crs=WGS84).to_crs(UTM_MUMBAI)
    transit_gdf = gpd.GeoDataFrame(transit_rows, crs=WGS84).to_crs(UTM_MUMBAI)

    # Deduplicate transit stations by name/proximity
    bldg_gdf.to_parquet(bldg_out, index=False)
    road_gdf.to_parquet(road_out, index=False)
    lu_gdf.to_parquet(lu_out, index=False)
    poi_gdf.to_parquet(poi_out, index=False)
    transit_gdf.to_parquet(transit_out, index=False)

    info = {
        "source_pbf": str(OSM_INDIA_PBF),
        "extract_seconds": round(elapsed, 1),
        "osm_buildings": int(len(bldg_gdf)),
        "osm_buildings_with_levels": int(bldg_gdf["levels"].notna().sum()),
        "osm_buildings_with_height": int(bldg_gdf["height_m"].notna().sum()),
        "osm_buildings_with_levels_or_height": int(
            (bldg_gdf["levels"].notna() | bldg_gdf["height_m"].notna()).sum()
        ),
        "osm_buildings_typed": int(bldg_gdf["osm_type_cat"].notna().sum()),
        "osm_buildings_type_counts": bldg_gdf["osm_type_cat"].value_counts(dropna=True).to_dict(),
        "osm_roads": int(len(road_gdf)),
        "osm_roads_width_source": road_gdf["width_source"].value_counts().to_dict(),
        "osm_landuse": int(len(lu_gdf)),
        "osm_landuse_counts": lu_gdf["landuse_cat"].value_counts().to_dict(),
        "osm_pois": int(len(poi_gdf)),
        "osm_poi_counts": poi_gdf["category"].value_counts().to_dict(),
        "osm_transit": int(len(transit_gdf)),
    }
    print("  OSM Mumbai Stats:", json.dumps(info, indent=2))
    return info


def main() -> None:
    ensure_dirs()
    wards, slums, bmc_info = ingest_bmc_boundaries()
    ms_info = ingest_microsoft_buildings(wards)
    ghsl_info = ingest_ghsl_clipped()
    osm_info = ingest_osm_mumbai()

    summary = {
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "bmc": bmc_info,
        "microsoft": ms_info,
        "ghsl_clip": ghsl_info,
        "osm": osm_info,
    }
    out_file = PROC_DIR / "ingest_stats.json"
    out_file.write_text(json.dumps(summary, indent=2))
    print(f"\nSaved {out_file}")


if __name__ == "__main__":
    main()
