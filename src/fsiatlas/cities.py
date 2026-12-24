"""Multi-city registry & real statutory FSI regulatory engines for 5 Indian metros.

Cities & statutory regimes:
- mumbai:    BMC (24 wards)  · Maharashtra DCPR 2034 (Reg 30(A) Table 12 + 35% fungible + 33(10)/33(19))
- pune:      PMC (15 wards)  · Maharashtra UDCPR 2020 (non-congested + 60% ancillary + TOD 4.0)
- bengaluru: BBMP (243 wards)· BDA RMP 2015 Table 10 (dual plot-area × road-width lower tier + TOD 4.0)
- hyderabad: GHMC (145 wards)· Telangana G.O.Ms.No.168 (uncapped numerical FSI; setback/height envelope benchmark)
- chennai:   GCC (201 wards) · Tamil Nadu TNCDBR 2019 (base 2.0 + high-rise tiers + 30–50% premium FSI)
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable


@dataclass(frozen=True)
class FSIRuleResult:
    tier_label: str
    fsi_basic: float
    fsi_max_cap: float
    fsi_max_bonus: float
    regime: str
    is_uncapped_envelope: bool
    excluded: bool


@dataclass(frozen=True)
class CitySpec:
    slug: str
    display_name: str
    state: str
    authority: str
    fsi_regime_name: str
    fsi_regime_short: str
    is_uncapped: bool
    utm_epsg: str
    bbox_wgs84: tuple[float, float, float, float]  # min_lon, min_lat, max_lon, max_lat
    ms_quadkeys: tuple[str, ...]
    wards_url: str
    ward_name_field: str
    ward_zone_field: str | None
    ghsl_source: str  # "local_r7_c26" or "s3_cog"
    cbds: dict[str, tuple[float, float]]  # name -> (lat, lon)


# Road-width bucket helper (shared tier axis across cross-city comparison charts)
def common_road_tier(road_width_m: float) -> str:
    w = float(road_width_m)
    if w < 9.0:
        return "<9m"
    if w < 12.0:
        return "9–12m"
    if w < 18.0:
        return "12–18m"
    if w < 27.0:
        return "18–27m"
    return "≥27m"


def pune_udcpr_lookup(
    road_width_m: float,
    dist_transit_m: float = 9999.0,
    pred_type: str = "residential_formal",
    lu: str = "unknown",
) -> FSIRuleResult:
    """Maharashtra UDCPR 2020 (outside congested area) + 60% ancillary + TOD 4.0."""
    if lu in ("airport_port", "water"):
        return FSIRuleResult(common_road_tier(road_width_m), 1.1, 2.0, 3.2, f"Excluded ({lu})", False, True)
    if lu == "green_ndz":
        return FSIRuleResult(common_road_tier(road_width_m), 0.2, 0.5, 0.5, "Green / Hill Slope (restricted)", False, False)

    w = max(0.0, float(road_width_m))
    if w < 9.0:
        cap, lbl = 2.0, "<9m"
    elif w < 12.0:
        cap, lbl = 2.4, "9–12m"
    elif w < 18.0:
        cap, lbl = 2.5, "12–18m"
    elif w < 24.0:
        cap, lbl = 2.7, "18–24m"
    elif w < 30.0:
        cap, lbl = 2.8, "24–30m"
    else:
        cap, lbl = 3.2, "≥30m"

    ancillary_mult = 1.80 if pred_type in ("commercial_office_retail", "institutional_public") else 1.60
    bonus = cap * ancillary_mult
    regime = "UDCPR 2020 Standard"

    # Transit-Oriented Development (within 500 m of metro/rail station & >=9 m road)
    if dist_transit_m <= 500.0 and w >= 9.0:
        cap = max(cap, 4.0)
        bonus = cap * ancillary_mult
        regime = "UDCPR TOD Zone (≤500 m)"

    return FSIRuleResult(common_road_tier(w), 1.10, round(cap, 3), round(bonus, 3), regime, False, False)


def bengaluru_rmp2015_lookup(
    road_width_m: float,
    plot_area_m2: float = 500.0,
    dist_transit_m: float = 9999.0,
    pred_type: str = "residential_formal",
    lu: str = "unknown",
) -> FSIRuleResult:
    """BDA RMP 2015 Table 10 dual Plot-Area × Road-Width FAR (lower row wins) + TOD 4.0."""
    w = max(0.0, float(road_width_m))
    a = max(10.0, float(plot_area_m2))
    if lu in ("airport_port", "water"):
        return FSIRuleResult(common_road_tier(w), 1.75, 1.75, 2.36, f"Excluded ({lu})", False, True)
    if lu == "green_ndz":
        return FSIRuleResult(common_road_tier(w), 0.25, 0.50, 0.50, "Valley / Green Belt (restricted)", False, False)

    # Road width FAR tier
    if w <= 12.0:
        rw_far = 1.75
    elif w <= 18.0:
        rw_far = 2.25
    elif w <= 24.0:
        rw_far = 2.50
    elif w <= 30.0:
        rw_far = 3.00
    else:
        rw_far = 3.25

    # Plot area FAR tier
    if a <= 360.0:
        pa_far = 1.75
    elif a <= 1000.0:
        pa_far = 2.25
    elif a <= 2000.0:
        pa_far = 2.50
    elif a <= 4000.0:
        pa_far = 3.00
    else:
        pa_far = 3.25

    # Dual matrix: lower of road-width and plot-area tiers governs
    base_far = min(rw_far, pa_far)
    if pred_type == "industrial_warehouse":
        base_far = min(base_far, 1.50)

    regime = "RMP 2015 Table 10"
    if w < 9.0:
        regime = "RMP 2015 (<9m, 15m height cap)"

    # Premium FAR + TDR (~35% indicative uplift on >=9m road; TOD 4.0 on >=12m within 500m)
    bonus = base_far * (1.35 if w >= 9.0 else 1.0)
    if dist_transit_m <= 500.0 and w >= 12.0 and pred_type != "industrial_warehouse":
        bonus = max(bonus, 4.0)
        regime = "RMP 2015 TOD Zone (≤500 m)"

    return FSIRuleResult(common_road_tier(w), round(base_far, 3), round(base_far, 3), round(bonus, 3), regime, False, False)


def hyderabad_go168_lookup(
    road_width_m: float,
    dist_transit_m: float = 9999.0,
    pred_type: str = "residential_formal",
    lu: str = "unknown",
) -> FSIRuleResult:
    """Telangana G.O.Ms.No.168 — NO hard numerical FSI limit.

    Building bulk is constrained only by road width, mandatory setbacks, and height limits.
    We return indicative setback-envelope FSI benchmarks strictly for comparison against capped cities
    and mark `is_uncapped_envelope = True`.
    """
    w = max(0.0, float(road_width_m))
    if lu in ("airport_port", "water"):
        return FSIRuleResult(common_road_tier(w), 2.0, 2.0, 2.0, f"Excluded ({lu})", True, True)
    if lu == "green_ndz":
        return FSIRuleResult(common_road_tier(w), 0.25, 0.50, 0.50, "Conservation / Lake Buffer", True, False)

    if w < 9.0:
        env = 2.0
    elif w < 12.0:
        env = 2.8
    elif w < 18.0:
        env = 4.0
    elif w < 27.0:
        env = 5.5
    else:
        env = 7.5

    return FSIRuleResult(
        common_road_tier(w),
        round(env * 0.70, 3),
        round(env, 3),
        round(env * 1.30, 3),
        "GO 168 Uncapped (Setback Envelope)",
        True,
        False,
    )


def chennai_tncdbr2019_lookup(
    road_width_m: float,
    dist_transit_m: float = 9999.0,
    pred_type: str = "residential_formal",
    lu: str = "unknown",
) -> FSIRuleResult:
    """Tamil Nadu Combined Development & Building Rules (TNCDBR) 2019."""
    w = max(0.0, float(road_width_m))
    if lu in ("airport_port", "water"):
        return FSIRuleResult(common_road_tier(w), 2.0, 2.0, 2.0, f"Excluded ({lu})", False, True)
    if lu == "green_ndz":
        return FSIRuleResult(common_road_tier(w), 0.25, 0.50, 0.50, "Open Space / Coastal Buffer", False, False)

    if w < 9.0:
        base, prem_mult, regime = 2.00, 1.00, "TNCDBR Non-High-Rise (<9m)"
    elif w < 12.0:
        base, prem_mult, regime = 2.00, 1.30, "TNCDBR Standard + 30% Prem"
    elif w < 18.0:
        base, prem_mult, regime = 2.50, 1.40, "TNCDBR Mid/High-Rise + 40% Prem"
    else:
        base, prem_mult, regime = 3.25, 1.50, "TNCDBR High-Rise + 50% Prem"

    if pred_type == "industrial_warehouse":
        base = min(base, 1.50)
        prem_mult = 1.00
        regime = "TNCDBR Industrial"

    return FSIRuleResult(
        common_road_tier(w),
        round(base, 3),
        round(base, 3),
        round(base * prem_mult, 3),
        regime,
        False,
        False,
    )


CITIES: dict[str, CitySpec] = {
    "mumbai": CitySpec(
        slug="mumbai",
        display_name="Mumbai",
        state="Maharashtra",
        authority="BMC (24 wards)",
        fsi_regime_name="DCPR 2034 (Reg 30A Table 12 + 35% Fungible)",
        fsi_regime_short="DCPR 2034 (1.0–3.5)",
        is_uncapped=False,
        utm_epsg="EPSG:32643",
        bbox_wgs84=(72.77, 18.89, 72.99, 19.28),
        ms_quadkeys=("123300311",),
        wards_url="https://raw.githubusercontent.com/datameet/Municipal_Spatial_Data/master/Mumbai/BMC_Wards.geojson",
        ward_name_field="name",
        ward_zone_field=None,
        ghsl_source="local_r7_c26",
        cbds={
            "NarimanPoint": (18.9256, 72.8242),
            "BKC": (19.0653, 72.8687),
            "LowerParel": (18.9977, 72.8286),
            "AndheriSEEPZ": (19.1260, 72.8740),
        },
    ),
    "pune": CitySpec(
        slug="pune",
        display_name="Pune",
        state="Maharashtra",
        authority="PMC (15 admin wards)",
        fsi_regime_name="UDCPR 2020 (2.0–3.2 + 60% Ancillary + TOD 4.0)",
        fsi_regime_short="UDCPR 2020 (2.0–3.2)",
        is_uncapped=False,
        utm_epsg="EPSG:32643",
        bbox_wgs84=(73.73, 18.42, 73.99, 18.64),
        ms_quadkeys=("123301202", "123301203"),
        wards_url="https://raw.githubusercontent.com/datameet/Municipal_Spatial_Data/master/Pune/pune-admin-wards_2017.geojson",
        ward_name_field="name",
        ward_zone_field=None,
        ghsl_source="local_r7_c26",
        cbds={
            "Shivajinagar": (18.5308, 73.8475),
            "Hinjawadi": (18.5913, 73.7389),
            "Kharadi": (18.5515, 73.9348),
            "Magarpatta": (18.5158, 73.9272),
        },
    ),
    "bengaluru": CitySpec(
        slug="bengaluru",
        display_name="Bengaluru",
        state="Karnataka",
        authority="BBMP (243 wards)",
        fsi_regime_name="BDA RMP 2015 Table 10 (1.75–3.25 + TOD 4.0)",
        fsi_regime_short="RMP 2015 (1.75–3.25)",
        is_uncapped=False,
        utm_epsg="EPSG:32643",
        bbox_wgs84=(77.46, 12.83, 77.76, 13.14),
        ms_quadkeys=("123303312",),
        wards_url="https://raw.githubusercontent.com/datameet/Municipal_Spatial_Data/master/Bangalore/BBMP.geojson",
        ward_name_field="KGISWardName",
        ward_zone_field=None,
        ghsl_source="s3_cog",
        cbds={
            "MGRoad": (12.9756, 77.6066),
            "Whitefield": (12.9698, 77.7499),
            "ElectronicCity": (12.8452, 77.6602),
            "Koramangala": (12.9352, 77.6245),
        },
    ),
    "hyderabad": CitySpec(
        slug="hyderabad",
        display_name="Hyderabad",
        state="Telangana",
        authority="GHMC (145 wards)",
        fsi_regime_name="G.O.Ms.No.168 (Uncapped FSI — Setback/Height Envelope)",
        fsi_regime_short="GO 168 (Uncapped)",
        is_uncapped=True,
        utm_epsg="EPSG:32644",
        bbox_wgs84=(78.30, 17.27, 78.62, 17.56),
        ms_quadkeys=("123301331", "123301333"),
        wards_url="https://raw.githubusercontent.com/datameet/Municipal_Spatial_Data/master/Hyderabad/ghmc-wards.geojson",
        ward_name_field="name",
        ward_zone_field=None,
        ghsl_source="local_r7_c26",
        cbds={
            "HITEC": (17.4435, 78.3772),
            "Gachibowli": (17.4401, 78.3489),
            "BanjaraHills": (17.4156, 78.4347),
            "Secunderabad": (17.4399, 78.4983),
        },
    ),
    "chennai": CitySpec(
        slug="chennai",
        display_name="Chennai",
        state="Tamil Nadu",
        authority="GCC (201 wards)",
        fsi_regime_name="TNCDBR 2019 (2.0–3.25 + 30–50% Premium)",
        fsi_regime_short="TNCDBR 2019 (2.0–3.25)",
        is_uncapped=False,
        utm_epsg="EPSG:32644",
        bbox_wgs84=(80.16, 12.89, 80.34, 13.23),
        ms_quadkeys=("123312212",),
        wards_url="https://raw.githubusercontent.com/datameet/Municipal_Spatial_Data/master/Chennai/Wards.geojson",
        ward_name_field="Ward_No",
        ward_zone_field="Zone_Name",
        ghsl_source="s3_cog",
        cbds={
            "AnnaSalai": (13.0604, 80.2496),
            "Guindy": (13.0067, 80.2206),
            "TaramaniOMR": (12.9863, 80.2432),
            "ParrysCorner": (13.0897, 80.2899),
        },
    ),
}

NEW_CITY_SLUGS = ("pune", "bengaluru", "hyderabad", "chennai")
ALL_CITY_SLUGS = ("mumbai", "pune", "bengaluru", "hyderabad", "chennai")

CITY_FSI_FUNCS: dict[str, Callable[..., FSIRuleResult]] = {
    "pune": pune_udcpr_lookup,
    "bengaluru": bengaluru_rmp2015_lookup,
    "hyderabad": hyderabad_go168_lookup,
    "chennai": chennai_tncdbr2019_lookup,
}

# Realistic gross floor area per resident (m2/person) for cities without official slum polygons
CITY_RES_M2_PER_PERSON = {
    "base": {"formal": 20.0, "dense_lowrise": 8.0, "commercial_mixed_share": 0.05},
    "low_density": {"formal": 25.0, "dense_lowrise": 10.0, "commercial_mixed_share": 0.0},
    "high_density": {"formal": 16.0, "dense_lowrise": 6.5, "commercial_mixed_share": 0.10},
}

GHSL_S3_COGS = {
    "anbh": "https://jrc-ghsl.s3.eu-central-1.amazonaws.com/ghs-built-h-anbh/r2023a/54009/100m/2018/GHS_BUILT_H_ANBH_E2018_GLOBE_R2023A_54009_100_V1_0.tif",
    "built_s": "https://jrc-ghsl.s3.eu-central-1.amazonaws.com/ghs-built-s/r2023a/54009/100m/2025/GHS_BUILT_S_E2025_GLOBE_R2023A_54009_100_V1_0.tif",
    "built_v": "https://jrc-ghsl.s3.eu-central-1.amazonaws.com/ghs-built-v/r2023a/54009/100m/2025/GHS_BUILT_V_E2025_GLOBE_R2023A_54009_100_V1_0.tif",
    "built_v_nres": "https://jrc-ghsl.s3.eu-central-1.amazonaws.com/ghs-built-v-nres/r2023a/54009/100m/2025/GHS_BUILT_V_NRES_E2025_GLOBE_R2023A_54009_100_V1_0.tif",
    "pop": "https://jrc-ghsl.s3.eu-central-1.amazonaws.com/ghs-pop/r2023a/54009/100m/2025/GHS_POP_E2025_GLOBE_R2023A_54009_100_V1_0.tif",
    "land": "https://jrc-ghsl.s3.eu-central-1.amazonaws.com/ghs-land/r2022a/54009/100m/2018/GHS_LAND_E2018_GLOBE_R2022A_54009_100_V1_0.tif",
}
