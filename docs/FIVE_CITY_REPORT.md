# FSIAtlas — 5-City India Building Stock, Occupancy & FSI Regulatory Synthesis

*Auto-generated directly from computed pipeline outputs (`main/outputs/cross_city_summary.json`). Zero hand-typed numbers.*

Across **5 major Indian metros** (**1,893,499** conflated buildings, **20.37 billion sq ft** modeled floor area, **48.2M** GHSL E2025 population, **22.83B sq ft** theoretical headroom) spanning **4 distinct real FSI regimes**:

## 1. Microsoft GlobalMLBuildingFootprints Audit (2026-11-12 Release)

| City | Authority | MS Bldgs | MS Height % | 0-MS Wards | MS → Conflated / GHSL | OSM Height-Tagged Recall |
|---|---|---:|---:|---:|---:|---:|
| **Mumbai** | BMC (24 wards) | 131,861 | 0.0% | 7 | 60.3% → **82.1%** | 39.3% (2,566/6,529) |
| **Pune** | PMC (15 admin wards) | 139,594 | 0.0% | 0 | 57.5% → **69.0%** | 85.8% (2,118/2,469) |
| **Bengaluru** | BBMP (243 wards) | 597,254 | 0.0% | 0 | 72.0% → **81.7%** | 78.9% (10,316/13,075) |
| **Hyderabad** | GHMC (145 wards) | 352,429 | 0.0% | 0 | 85.5% → **90.5%** | 89.1% (1,160/1,302) |
| **Chennai** | GCC (201 wards) | 396,320 | 0.0% | 0 | 76.1% → **81.2%** | 91.4% (7,216/7,896) |

*Note:* Every audited Indian tile has **0.0% non-null heights**. Conflating non-overlapping OSM gap-fill polygons restores complete municipal ward coverage across all 5 cities.

![Five-city Microsoft audit](../outputs/figures/07_five_city_ms_audit.png)

## 2. Spatial Block CV Models & Ward-Level GHSL E2025 Validation

| City | Total Bldgs | Typology Macro-F1 (Acc) | Floors GT (n) | MAE (ML vs GHSL) | log-R² (ML vs GHSL) | Ward `BUILT_V` `r` (`ρ`) | Ward `POP` `r` (`ρ`)* |
|---|---:|---|---:|---:|---:|---:|---:|
| **Mumbai** | 170,067 | 5-class: **0.716** (90.8%) | 6,563 | 3.72 vs 4.41 | **0.463** vs 0.135 | **0.924** (ρ=0.912) | 0.914 (ρ=0.930) |
| **Pune** | 170,958 | 4-class: **0.613** (80.4%) | 1,989 | 2.46 vs 2.69 | **0.204** vs -0.056 | **0.979** (ρ=0.893) | 0.615 (ρ=0.464) |
| **Bengaluru** | 715,070 | 4-class: **0.834** (86.3%) | 12,918 | 2.64 vs 3.77 | **0.511** vs -0.405 | **0.885** (ρ=0.955) | 0.007 (ρ=0.016) |
| **Hyderabad** | 403,072 | 4-class: **0.579** (83.7%) | 1,256 | 2.94 vs 3.45 | **0.299** vs -0.265 | **0.888** (ρ=0.929) | 0.436 (ρ=0.597) |
| **Chennai** | 434,332 | 4-class: **0.750** (75.6%) | 4,183 | 1.80 vs 2.19 | **0.245** vs -0.243 | **0.913** (ρ=0.904) | 0.587 (ρ=0.726) |

*\*Note on Bengaluru `GHSL POP`:* EU JRC GHSL R2023A E2025 exhibits a sharp taluk-level census disaggregation cliff across BBMP's 243 wards (e.g., Whitefield `6,488`, Varthur `3,141`, Banashankari Temple `995` vs. Shantala Nagar `220,884`). By contrast, our bottom-up modeled floor area correlates tightly with GHSL's satellite **built volume** (`GHS_BUILT_V`) in Bengaluru (`r = 0.885`, `ρ = 0.955`) and across all 5 metros!

![Five-city validation and headroom](../outputs/figures/09_five_city_validation_headroom.png)

## 3. Realized FSI vs. Statutory Regimes (Capped vs. Uncapped Hyderabad)

| City | FSI Regime | Stock (sq ft) | Area-Wt Floors | 250 m Grid FSI Med (P90) | Mean Cap / Env | % Grid > Cap | 250 m `ρ` vs Cap | Headroom (sq ft / +Res) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **Mumbai** | DCPR 2034 (1.0–3.5) | 3.92B | 5.4 | **1.63** (P90 3.47) | 1.82 | 44.4% | **0.1642** | 2.00B (+5.97M) |
| **Pune** | UDCPR 2020 (2.0–3.2) | 1.80B | 4.0 | **1.05** (P90 2.17) | 2.59 | 7.3% | **0.2098** | 2.88B (+10.18M) |
| **Bengaluru** | RMP 2015 (1.75–3.25) | 6.24B | 3.3 | **1.29** (P90 2.52) | 1.75 | 29.1% | **0.068** | 5.67B (+17.58M) |
| **Hyderabad** | GO 168 (Uncapped) | 5.13B | 3.2 | **1.37** (P90 2.69) | 2.82 | 8.7% | **0.2052** | 7.95B (+26.09M) |
| **Chennai** | TNCDBR 2019 (2.0–3.25) | 3.27B | 3.0 | **1.03** (P90 2.10) | 2.04 | 11.3% | **0.1924** | 4.34B (+13.10M) |

![Five-city FSI regimes](../outputs/figures/08_five_city_fsi_regimes.png)

## 4. Integration into `IndiaGeoHarness`
- Compiled bundle exported to `IndiaGeoHarness/main/data/urban_fsi/urban_fsi_summary.json` and `IndiaGeoHarness/main/web/urban-fsi/`.
- CLI: `python3 -m geoharness urban-fsi` and `python3 -m geoharness urban-fsi --lat <lat> --lon <lon>`.
- Local observatory: `/urban-fsi/` linked from `IndiaGeoHarness/main/web/index.html`.
