"""Configuration, regulatory constants, and paths for FSIAtlas (Greater Mumbai)."""

from __future__ import annotations
import os

from dataclasses import dataclass
from pathlib import Path

MAIN_DIR = Path(__file__).resolve().parents[2]
DATA_DIR = MAIN_DIR / "data"
RAW_DIR = DATA_DIR / "raw"
PROC_DIR = DATA_DIR / "processed"
GHSL_CLIP_DIR = PROC_DIR / "ghsl"
OUT_DIR = MAIN_DIR / "outputs"
FIG_DIR = OUT_DIR / "figures"
DOCS_DIR = MAIN_DIR / "docs"
WEB_DIR = MAIN_DIR / "web"
WEB_DATA_DIR = WEB_DIR / "data"

# Shared read-only host datasets
OSM_INDIA_PBF = Path(os.environ.get("OSM_INDIA_PBF", str(DATA_DIR / "raw" / "osm" / "india.osm.pbf")))
GHSL_RAW_DIR = Path(os.environ.get("GHSL_RAW_DIR", str(DATA_DIR / "raw" / "ghsl")))

# Remote open datasets
MS_MANIFEST_URL = "https://bfppub.blob.core.windows.net/%24web/2026-11-12/dataset-links.csv"
MS_MUMBAI_FALLBACK_URL = (
    "https://bfppub.z5.web.core.windows.net/2026-11-12/global-buildings.geojsonl/"
    "RegionName=India/quadkey=123300311/"
    "part-00055-4b4e6876-7466-49a9-940f-834dab87ccde.c000.csv.gz"
)
MS_MUMBAI_QUADKEY = "123300311"
BMC_WARDS_URL = (
    "https://raw.githubusercontent.com/datameet/Municipal_Spatial_Data/master/Mumbai/BMC_Wards.geojson"
)
BMC_SLUMS_URL = (
    "https://raw.githubusercontent.com/datameet/Municipal_Spatial_Data/master/Mumbai/slumClusters.geojson"
)

# Coordinate reference systems
WGS84 = "EPSG:4326"
UTM_MUMBAI = "EPSG:32643"   # UTM Zone 43N (metric)
MOLLWEIDE = "ESRI:54009"    # GHSL native projection (matches GeoTIFF src.crs)

# Greater Mumbai BMC bounding box (min_lon, min_lat, max_lon, max_lat)
MUMBAI_BBOX_WGS84 = (72.77, 18.89, 72.99, 19.28)

SQM_TO_SQFT = 10.763910416709722

# BMC Administrative Wards split under DCPR 2034
ISLAND_CITY_WARDS = frozenset({"A", "B", "C", "D", "E", "F/N", "F/S", "G/N", "G/S"})
SUBURB_WARDS = frozenset({
    "H/E", "H/W", "K/E", "K/W", "L", "M/E", "M/W",
    "N", "P/N", "P/S", "R/C", "R/N", "R/S", "S", "T",
})
ALL_WARDS = ISLAND_CITY_WARDS | SUBURB_WARDS

# Official Census 2011 population for all 24 BMC administrative wards
# (Sum = 12,442,373 — standard Census 2011 Greater Mumbai municipal ward total)
WARD_CENSUS_2011 = {
    "A": 185014,
    "B": 127290,
    "C": 166161,
    "D": 346866,
    "E": 393286,
    "F/N": 529034,
    "F/S": 360972,
    "G/N": 599039,
    "G/S": 377749,
    "H/E": 557239,
    "H/W": 307581,
    "K/E": 823885,
    "K/W": 748688,
    "L": 902225,
    "M/E": 807720,
    "M/W": 411893,
    "N": 622853,
    "P/N": 941366,
    "P/S": 463507,
    "R/C": 562162,
    "R/N": 431368,
    "R/S": 691229,
    "S": 743783,
    "T": 341463,
}

WARD_AREAS_DESC = {
    "A": "Colaba, Fort, Nariman Point",
    "B": "Dongri, Sandhurst Rd",
    "C": "Marine Lines, Bhuleshwar",
    "D": "Malabar Hill, Tardeo, Grant Rd",
    "E": "Byculla, Mumbai Central",
    "F/N": "Matunga, Wadala, Sion",
    "F/S": "Parel, Sewri",
    "G/N": "Dharavi, Dadar, Mahim",
    "G/S": "Worli, Lower Parel, Prabhadevi",
    "H/E": "Bandra E, BKC, Santacruz E",
    "H/W": "Bandra W, Khar W, Santacruz W",
    "K/E": "Andheri E, Vile Parle E, Jogeshwari E",
    "K/W": "Andheri W, Vile Parle W, Versova",
    "L": "Kurla, Saki Naka, Chandivali",
    "M/E": "Govandi, Mankhurd, Deonar",
    "M/W": "Chembur, Trombay",
    "N": "Ghatkopar, Vikhroli",
    "P/N": "Malad",
    "P/S": "Goregaon",
    "R/C": "Borivali",
    "R/N": "Dahisar",
    "R/S": "Kandivali",
    "S": "Bhandup, Kanjurmarg, Powai",
    "T": "Mulund",
}

# Key Mumbai CBD / commercial hub anchors (lat, lon)
MUMBAI_CBDS = {
    "NarimanPoint": (18.9256, 72.8242),
    "BKC": (19.0653, 72.8687),
    "LowerParel": (18.9977, 72.8286),
    "AndheriSEEPZ": (19.1260, 72.8740),
}

# 5 Building Typology Classes
BUILDING_TYPES = [
    "residential_formal",
    "residential_informal",
    "commercial_office_retail",
    "industrial_warehouse",
    "institutional_public",
]

# Floor-to-floor height assumptions (meters) by predicted building type
FLOOR_HEIGHT_M = {
    "residential_formal": 3.1,
    "residential_informal": 3.0,
    "commercial_office_retail": 3.6,
    "industrial_warehouse": 4.5,
    "institutional_public": 3.6,
}

# NBC 2016 Part 4 Table 3 occupant load factors (gross m2 per person)
NBC_2016_M2_PER_PERSON = {
    "residential_formal": 12.5,
    "residential_informal": 12.5,
    "commercial_office_retail": 8.0,   # blended: 10.0 office / 3.0-6.0 retail
    "industrial_warehouse": 12.0,      # blended: 10.0 factory / 20.0 warehouse
    "institutional_public": 7.0,       # blended: 4.0 education / 10.0 institutional
}

# Empirical Mumbai residential nighttime gross floor area per resident (m2/person)
# (Gross built-up includes walls, lobbies, circulation & vacancies: ~1.35-1.4x carpet area)
MUMBAI_RES_M2_PER_PERSON = {
    "base": {"formal": 20.0, "informal": 5.0, "commercial_mixed_share": 0.05},
    "low_density": {"formal": 25.0, "informal": 6.5, "commercial_mixed_share": 0.0},
    "high_density": {"formal": 16.0, "informal": 4.0, "commercial_mixed_share": 0.10},
}

# Realistic workplace/visitor gross m2 per person (daytime non-residential capacity)
MUMBAI_DAYTIME_M2_PER_PERSON = {
    "commercial_office_retail": 12.0,
    "industrial_warehouse": 22.0,
    "institutional_public": 10.0,
}

# Mumbai DCPR 2034 Regulation 30(A) Table 12 (Basic + Premium + TDR)
@dataclass(frozen=True)
class FSITier:
    label: str
    min_width_m: float
    max_width_m: float
    basic: float
    premium: float
    tdr: float
    max_table12: float


DCPR_ISLAND_CITY_TIERS = (
    FSITier("<9m", 0.0, 9.0, 1.33, 0.00, 0.00, 1.33),
    FSITier("9–12m", 9.0, 12.0, 1.33, 0.50, 0.17, 2.00),
    FSITier("12–18m", 12.0, 18.0, 1.33, 0.62, 0.45, 2.40),
    FSITier("18–27m", 18.0, 27.0, 1.33, 0.73, 0.64, 2.70),
    FSITier("≥27m", 27.0, float("inf"), 1.33, 0.84, 0.83, 3.00),
)

DCPR_SUBURB_TIERS = (
    FSITier("<9m", 0.0, 9.0, 1.00, 0.00, 0.00, 1.00),
    FSITier("9–12m", 9.0, 12.0, 1.00, 0.50, 0.50, 2.00),
    FSITier("12–18m", 12.0, 18.0, 1.00, 0.60, 0.90, 2.50),
    FSITier("18–27m", 18.0, 27.0, 1.00, 0.70, 1.30, 3.00),
    FSITier("≥27m", 27.0, float("inf"), 1.00, 0.80, 1.70, 3.50),
)

DCPR_FUNGIBLE_MULT = 1.35  # Up to 35% Fungible Compensatory Area

# Mumbai standard right-of-way width fallback by OSM highway class (meters)
OSM_HIGHWAY_WIDTH_M = {
    "motorway": 30.0,
    "motorway_link": 18.3,
    "trunk": 30.0,
    "trunk_link": 18.3,
    "primary": 24.0,
    "primary_link": 15.0,
    "secondary": 18.3,
    "secondary_link": 13.4,
    "tertiary": 13.4,
    "tertiary_link": 10.0,
    "residential": 9.15,
    "unclassified": 9.15,
    "living_street": 6.0,
    "service": 6.0,
    "road": 9.15,
}
DRIVABLE_HIGHWAYS = frozenset(OSM_HIGHWAY_WIDTH_M.keys())

GHSL_TILE_FILES = {
    "anbh": "GHS_BUILT_H_ANBH_E2018_GLOBE_R2023A_54009_100_V1_0_R7_C26",
    "built_s": "GHS_BUILT_S_E2025_GLOBE_R2023A_54009_100_V1_0_R7_C26",
    "built_v": "GHS_BUILT_V_E2025_GLOBE_R2023A_54009_100_V1_0_R7_C26",
    "built_v_nres": "GHS_BUILT_V_NRES_E2025_GLOBE_R2023A_54009_100_V1_0_R7_C26",
    "pop": "GHS_POP_E2025_GLOBE_R2023A_54009_100_V1_0_R7_C26",
    "land": "GHS_LAND_E2018_GLOBE_R2022A_54009_100_V1_0_R7_C26",
}


def dcpr_table12_lookup(road_width_m: float, is_island_city: bool) -> FSITier:
    """Return the exact DCPR 2034 Regulation 30(A) Table 12 tier for a given road width & zone."""
    w = max(0.0, float(road_width_m))
    tiers = DCPR_ISLAND_CITY_TIERS if is_island_city else DCPR_SUBURB_TIERS
    for tier in tiers:
        if tier.min_width_m <= w < tier.max_width_m:
            return tier
    return tiers[-1]


def dcpr_reg33_19_commercial_fsi(road_width_m: float) -> float | None:
    """Return DCPR 2034 Reg 33(19) commercial FSI cap (None if road width < 12m)."""
    w = float(road_width_m)
    if w >= 27.0:
        return 5.0
    if w >= 18.0:
        return 4.0
    if w >= 12.0:
        return 3.0
    return None


def dcpr_reg33_10_slum_fsi(road_width_m: float) -> float:
    """Return indicative DCPR 2034 Reg 33(10) slum rehabilitation permissible FSI."""
    return 4.0 if float(road_width_m) >= 12.0 else 3.0


def ensure_dirs() -> None:
    for d in (RAW_DIR, PROC_DIR, GHSL_CLIP_DIR, OUT_DIR, FIG_DIR, DOCS_DIR, WEB_DIR, WEB_DATA_DIR):
        d.mkdir(parents=True, exist_ok=True)
