"""Multi-city ingestion for Pune, Bengaluru, Hyderabad, and Chennai.

Performs:
1. DataMeet municipal ward GeoJSON downloads
2. Microsoft GlobalMLBuildingFootprints (2026-11-12) quadkey downloads & exact height/conf audit
3. GHSL R2023A 100 m raster clipping (local R7_C26 zips or S3 COG HTTP range reads)
4. ONE single-pass OSM India PBF extraction simultaneously covering all 4 cities
"""

from __future__ import annotations

import csv
import gzip
import io
import json
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import geopandas as gpd
import numpy as np
import osmium
import rasterio
import requests
from pyproj import Transformer
from rasterio.windows import from_bounds
from shapely.geometry import LineString, Point, Polygon, shape
from shapely.ops import unary_union
from shapely.prepared import prep
from shapely.validation import make_valid

from fsiatlas.cities import CITIES, GHSL_S3_COGS, NEW_CITY_SLUGS, CitySpec
from fsiatlas.config import (
    DATA_DIR,
    DRIVABLE_HIGHWAYS,
    GHSL_RAW_DIR,
    GHSL_TILE_FILES,
    MOLLWEIDE,
    MS_MANIFEST_URL,
    OSM_INDIA_PBF,
    RAW_DIR,
    WGS84,
)
from fsiatlas.ingest import (
    _download_file,
    classify_landuse,
    classify_osm_building,
    classify_poi,
    parse_height_m,
    parse_levels,
    parse_road_width_m,
)


def city_data_dir(slug: str) -> Path:
    d = DATA_DIR / "cities" / slug
    (d / "ghsl").mkdir(parents=True, exist_ok=True)
    return d


def _load_ms_manifest() -> dict[str, str]:
    r = requests.get(MS_MANIFEST_URL, timeout=30, headers={"User-Agent": "FSIAtlas-Research/0.1"})
    r.raise_for_status()
    return {
        row["QuadKey"]: row["Url"]
        for row in csv.DictReader(io.StringIO(r.text))
        if row.get("Location") == "India"
    }


def ingest_wards(spec: CitySpec) -> gpd.GeoDataFrame:
    cdir = city_data_dir(spec.slug)
    out = cdir / "wards.parquet"
    raw = _download_file(spec.wards_url, RAW_DIR / f"{spec.slug}_wards.geojson")
    gdf = gpd.read_file(raw)
    if gdf.crs is None:
        gdf = gdf.set_crs(WGS84)
    gdf = gdf.to_crs(spec.utm_epsg)
    gdf["geometry"] = gdf["geometry"].apply(make_valid)
    gdf = gdf[~gdf.geometry.is_empty & gdf.geometry.notna()].copy()

    def _wlabel(row):
        base = str(row.get(spec.ward_name_field, "")).strip()
        if spec.ward_zone_field and spec.ward_zone_field in row and str(row[spec.ward_zone_field]).strip():
            return f"W{base} ({str(row[spec.ward_zone_field]).strip().title()})"
        return base if base else f"W{row.name}"

    gdf["ward"] = gdf.apply(_wlabel, axis=1)
    # Deduplicate identical ward names cleanly
    counts: dict[str, int] = {}
    uniq = []
    for w in gdf["ward"]:
        k = counts.get(w, 0) + 1
        counts[w] = k
        uniq.append(w if k == 1 else f"{w}_{k}")
    gdf["ward"] = uniq
    gdf["ward_area_km2"] = (gdf.geometry.area / 1e6).astype(np.float32)
    gdf = gdf[["ward", "ward_area_km2", "geometry"]].reset_index(drop=True)
    gdf.to_parquet(out, index=False)
    print(f"  [wards:{spec.slug}] {len(gdf)} wards, {float(gdf['ward_area_km2'].sum()):.1f} km²")
    return gdf


def ingest_ms_city(spec: CitySpec, wards_utm: gpd.GeoDataFrame, manifest: dict[str, str]) -> dict[str, Any]:
    cdir = city_data_dir(spec.slug)
    out = cdir / "ms_buildings.parquet"
    wards_wgs = wards_utm.to_crs(WGS84)
    union_wgs = unary_union(wards_wgs.geometry)
    minx, miny, maxx, maxy = union_wgs.bounds
    prep_u = prep(union_wgs)

    geoms, heights, confs = [], [], []
    tile_total = tile_h = tile_c = in_h = in_c = 0
    total_gz_mb = 0.0
    t0 = time.time()

    for qk in spec.ms_quadkeys:
        url = manifest.get(qk)
        if not url:
            print(f"  [warn:{spec.slug}] quadkey {qk} missing from manifest!")
            continue
        gz = _download_file(url, RAW_DIR / f"ms_india_{qk}.csv.gz", timeout=240)
        total_gz_mb += gz.stat().st_size / 1e6
        with gzip.open(gz, "rt", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                tile_total += 1
                feat = json.loads(line)
                props = feat.get("properties") or {}
                h = props.get("height")
                c = props.get("confidence")
                hv = isinstance(h, (int, float)) and h > 0
                cv = isinstance(c, (int, float)) and c > 0
                if hv:
                    tile_h += 1
                if cv:
                    tile_c += 1
                gd = feat.get("geometry")
                if not gd:
                    continue
                coords = gd.get("coordinates")
                if not coords or not coords[0]:
                    continue
                x0, y0 = coords[0][0][0], coords[0][0][1]
                if not (minx - 0.01 <= x0 <= maxx + 0.01 and miny - 0.01 <= y0 <= maxy + 0.01):
                    continue
                g = shape(gd)
                if not g.is_valid:
                    g = make_valid(g)
                if g.geom_type != "Polygon":
                    polys = [p for p in getattr(g, "geoms", []) if p.geom_type == "Polygon"]
                    if not polys:
                        continue
                    g = max(polys, key=lambda p: p.area)
                if prep_u.intersects(g.centroid):
                    geoms.append(g)
                    heights.append(float(h) if hv else np.nan)
                    confs.append(float(c) if cv else np.nan)
                    if hv:
                        in_h += 1
                    if cv:
                        in_c += 1

    gdf = gpd.GeoDataFrame(
        {
            "bldg_id": np.arange(len(geoms), dtype=np.int32),
            "ms_height_m": np.array(heights, dtype=np.float32),
            "ms_confidence": np.array(confs, dtype=np.float32),
        },
        geometry=geoms,
        crs=WGS84,
    ).to_crs(spec.utm_epsg)
    gdf["footprint_m2"] = gdf.geometry.area.astype(np.float32)
    gdf = gdf[gdf["footprint_m2"] >= 5.0].reset_index(drop=True)
    gdf["bldg_id"] = np.arange(len(gdf), dtype=np.int32)
    gdf.to_parquet(out, index=False)

    n = max(len(geoms), 1)
    info = {
        "quadkeys": list(spec.ms_quadkeys),
        "tile_gz_mb": round(total_gz_mb, 2),
        "tile_total_buildings": int(tile_total),
        "tile_height_pct": round(100.0 * tile_h / max(tile_total, 1), 3),
        "tile_conf_pct": round(100.0 * tile_c / max(tile_total, 1), 3),
        "city_buildings_raw": int(len(geoms)),
        "city_buildings_kept": int(len(gdf)),
        "city_height_pct": round(100.0 * in_h / n, 3),
        "city_conf_pct": round(100.0 * in_c / n, 3),
        "city_total_footprint_km2": round(float(gdf["footprint_m2"].sum() / 1e6), 3),
        "city_median_footprint_m2": round(float(gdf["footprint_m2"].median()), 2) if len(gdf) else 0.0,
        "city_p95_footprint_m2": round(float(gdf["footprint_m2"].quantile(0.95)), 2) if len(gdf) else 0.0,
        "parse_seconds": round(time.time() - t0, 1),
    }
    print(
        f"  [ms:{spec.slug}] kept={info['city_buildings_kept']:,} "
        f"fp={info['city_total_footprint_km2']:.2f}km² "
        f"h%={info['tile_height_pct']:.1f} c%={info['tile_conf_pct']:.1f} ({info['parse_seconds']:.1f}s)"
    )
    return info


def ingest_ghsl_city(spec: CitySpec, wards_utm: gpd.GeoDataFrame) -> dict[str, Any]:
    gdir = city_data_dir(spec.slug) / "ghsl"
    min_lon, min_lat, max_lon, max_lat = wards_utm.to_crs(WGS84).total_bounds
    tr = Transformer.from_crs(WGS84, MOLLWEIDE, always_xy=True)
    xs, ys = [], []
    for lo in (min_lon - 0.03, max_lon + 0.03):
        for la in (min_lat - 0.03, max_lat + 0.03):
            x, y = tr.transform(lo, la)
            xs.append(x)
            ys.append(y)
    moll_bounds = (min(xs), min(ys), max(xs), max(ys))

    stats = {}
    for key in ("anbh", "built_s", "built_v", "built_v_nres", "pop", "land"):
        out_path = gdir / f"{key}.tif"
        if out_path.exists() and out_path.stat().st_size > 1000:
            with rasterio.open(out_path) as src:
                arr = src.read(1)
                pos = arr[(arr > 0) & np.isfinite(arr)]
                stats[key] = {"shape": list(arr.shape), "pos_pixels": int(pos.size), "sum": round(float(pos.sum()), 1) if pos.size else 0.0, "cached": True}
            continue

        if spec.ghsl_source == "local_r7_c26":
            base = GHSL_TILE_FILES[key]
            uri = f"zip://{GHSL_RAW_DIR / f'{base}.zip'}!/{base}.tif"
        else:
            uri = GHSL_S3_COGS[key]

        with rasterio.open(uri) as src:
            win = from_bounds(*moll_bounds, transform=src.transform).round_offsets().round_lengths()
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
            nd = src.nodata
            valid = data[data != nd] if nd is not None else data.ravel()
            pos = valid[np.isfinite(valid) & (valid > 0)]
            stats[key] = {
                "shape": list(data.shape),
                "pos_pixels": int(pos.size),
                "sum": round(float(pos.sum()), 1) if pos.size else 0.0,
                "max": round(float(pos.max()), 1) if pos.size else 0.0,
            }
    print(f"  [ghsl:{spec.slug}] src={spec.ghsl_source} built_s_px={stats['built_s']['pos_pixels']:,} pop_bbox={stats['pop']['sum']:,.0f}")
    return stats


def ingest_osm_four_cities(specs: list[CitySpec]) -> dict[str, dict[str, Any]]:
    """Single-pass read of india-261115.osm.pbf extracting all 4 cities at once."""
    need = [
        s for s in specs
        if not all((city_data_dir(s.slug) / fn).exists() for fn in (
            "osm_buildings.parquet", "osm_roads.parquet", "osm_landuse.parquet", "osm_pois.parquet", "osm_transit.parquet"
        ))
    ]
    out_stats: dict[str, dict[str, Any]] = {}
    if not need:
        print("  [osm] all 4 cities cached")
        for s in specs:
            d = city_data_dir(s.slug)
            b = gpd.read_parquet(d / "osm_buildings.parquet")
            out_stats[s.slug] = {
                "osm_buildings": len(b),
                "osm_buildings_with_levels_or_height": int((b["levels"].notna() | b["height_m"].notna()).sum()),
                "cached": True,
            }
        return out_stats

    print(f"\n=== Single-pass OSM extraction for {[s.slug for s in need]} ===")
    t0 = time.time()
    bufs = {
        s.slug: {"bldg": [], "road": [], "lu": [], "poi": [], "transit": []}
        for s in need
    }
    bboxes = {s.slug: s.bbox_wgs84 for s in need}
    g_min_lon = min(b[0] for b in bboxes.values()) - 0.03
    g_min_lat = min(b[1] for b in bboxes.values()) - 0.03
    g_max_lon = max(b[2] for b in bboxes.values()) + 0.03
    g_max_lat = max(b[3] for b in bboxes.values()) + 0.03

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
            if not (g_min_lon <= lon <= g_max_lon and g_min_lat <= lat <= g_max_lat):
                continue
            hits = [sl for sl, (x0, y0, x1, y1) in bboxes.items() if x0 <= lon <= x1 and y0 <= lat <= y1]
            if not hits:
                continue
            t = obj.tags
            rw = t.get("railway")
            pt = t.get("public_transport")
            is_tr = rw in {"station", "halt", "subway_entrance"} or (pt == "station" and rw != "stop")
            poi_cat = None
            if any(k in t for k in ("amenity", "shop", "office", "industrial", "craft", "healthcare", "tourism")):
                poi_cat = classify_poi(dict(t))
            for sl in hits:
                if is_tr:
                    bufs[sl]["transit"].append({
                        "osm_id": f"n{obj.id}", "name": t.get("name", ""), "mode": rw or pt or "station", "geometry": Point(lon, lat)
                    })
                if poi_cat:
                    bufs[sl]["poi"].append({
                        "osm_id": f"n{obj.id}", "category": poi_cat, "name": t.get("name", ""), "geometry": Point(lon, lat)
                    })
            continue

        if not obj.is_way():
            continue

        it = iter(obj.nodes)
        nd0 = next(it, None)
        if nd0 is None or not nd0.location.valid():
            continue
        lon0, lat0 = nd0.location.lon, nd0.location.lat
        if not (g_min_lon <= lon0 <= g_max_lon and g_min_lat <= lat0 <= g_max_lat):
            continue
        hits = [sl for sl, (x0, y0, x1, y1) in bboxes.items() if (x0 - 0.02) <= lon0 <= (x1 + 0.02) and (y0 - 0.02) <= lat0 <= (y1 + 0.02)]
        if not hits:
            continue

        pts = [(lon0, lat0)]
        for nd in it:
            if nd.location.valid():
                pts.append((nd.location.lon, nd.location.lat))
        if len(pts) < 2:
            continue

        td = dict(obj.tags)
        hw = td.get("highway")
        is_closed = len(pts) >= 4 and pts[0] == pts[-1]

        if hw and hw in DRIVABLE_HIGHWAYS:
            w_m, w_src = parse_road_width_m(td, hw)
            ls = LineString(pts)
            for sl in hits:
                bufs[sl]["road"].append({
                    "osm_id": f"w{obj.id}", "highway": hw, "name": td.get("name", ""), "width_m": w_m, "width_source": w_src, "geometry": ls
                })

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
                poi_cat = classify_poi(td)
                ct = poly.centroid if poi_cat else None
                for sl in hits:
                    bufs[sl]["bldg"].append({
                        "osm_id": f"w{obj.id}", "building": td.get("building", ""), "osm_type_cat": b_cat,
                        "levels": levels, "height_m": height_m, "name": td.get("name", ""), "geometry": poly,
                    })
                    if poi_cat and ct is not None:
                        bufs[sl]["poi"].append({
                            "osm_id": f"w{obj.id}", "category": poi_cat, "name": td.get("name", ""), "geometry": ct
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
                        for sl in hits:
                            bufs[sl]["lu"].append({
                                "osm_id": f"w{obj.id}", "landuse_cat": lu_cat, "name": td.get("name", ""), "geometry": poly
                            })
                except Exception:
                    pass

    elapsed = time.time() - t0
    print(f"  [osm] single pass finished in {elapsed:.1f}s")
    for s in need:
        d = city_data_dir(s.slug)
        b = bufs[s.slug]
        bg = gpd.GeoDataFrame(b["bldg"], crs=WGS84).to_crs(s.utm_epsg)
        rg = gpd.GeoDataFrame(b["road"], crs=WGS84).to_crs(s.utm_epsg)
        lg = gpd.GeoDataFrame(b["lu"], crs=WGS84).to_crs(s.utm_epsg)
        pg = gpd.GeoDataFrame(b["poi"], crs=WGS84).to_crs(s.utm_epsg)
        tg = gpd.GeoDataFrame(b["transit"], crs=WGS84).to_crs(s.utm_epsg)
        bg.to_parquet(d / "osm_buildings.parquet", index=False)
        rg.to_parquet(d / "osm_roads.parquet", index=False)
        lg.to_parquet(d / "osm_landuse.parquet", index=False)
        pg.to_parquet(d / "osm_pois.parquet", index=False)
        tg.to_parquet(d / "osm_transit.parquet", index=False)
        info = {
            "extract_seconds": round(elapsed, 1),
            "osm_buildings": int(len(bg)),
            "osm_buildings_with_levels": int(bg["levels"].notna().sum()),
            "osm_buildings_with_height": int(bg["height_m"].notna().sum()),
            "osm_buildings_with_levels_or_height": int((bg["levels"].notna() | bg["height_m"].notna()).sum()),
            "osm_buildings_typed": int(bg["osm_type_cat"].notna().sum()),
            "osm_roads": int(len(rg)),
            "osm_landuse": int(len(lg)),
            "osm_pois": int(len(pg)),
            "osm_transit": int(len(tg)),
        }
        out_stats[s.slug] = info
        print(f"  [osm:{s.slug}] bldgs={info['osm_buildings']:,} lh={info['osm_buildings_with_levels_or_height']:,} typed={info['osm_buildings_typed']:,} roads={info['osm_roads']:,} transit={info['osm_transit']:,}")
    return out_stats


def main() -> None:
    specs = [CITIES[s] for s in NEW_CITY_SLUGS]
    print("=== [1/3] Downloading Wards, Microsoft Footprints & GHSL Clips ===")
    manifest = _load_ms_manifest()
    wards_map: dict[str, gpd.GeoDataFrame] = {}
    ms_map: dict[str, dict[str, Any]] = {}
    ghsl_map: dict[str, dict[str, Any]] = {}
    for spec in specs:
        print(f"\n--- {spec.display_name} ({spec.state}) ---")
        w = ingest_wards(spec)
        wards_map[spec.slug] = w
        ms_map[spec.slug] = ingest_ms_city(spec, w, manifest)
        ghsl_map[spec.slug] = ingest_ghsl_city(spec, w)

    print("\n=== [2/3] Single-pass OSM Extraction ===")
    osm_map = ingest_osm_four_cities(specs)

    print("\n=== [3/3] Writing per-city ingest_stats.json ===")
    for spec in specs:
        summary = {
            "generated_utc": datetime.now(timezone.utc).isoformat(),
            "city": spec.slug,
            "display_name": spec.display_name,
            "wards_count": int(len(wards_map[spec.slug])),
            "ward_area_km2": round(float(wards_map[spec.slug]["ward_area_km2"].sum()), 2),
            "microsoft": ms_map[spec.slug],
            "ghsl_clip": ghsl_map[spec.slug],
            "osm": osm_map.get(spec.slug, {}),
        }
        (city_data_dir(spec.slug) / "ingest_stats.json").write_text(json.dumps(summary, indent=2))
    print("Done ingesting all 4 cities!")


if __name__ == "__main__":
    main()
