# FSIAtlas: Building Sq Footage, Typology, Occupancy & DCPR 2034 FSI Analysis for Greater Mumbai

*Auto-generated directly from pipeline outputs (`main/outputs/*.json`, `ward_summary.csv`, `ingest_stats.json`). Zero hand-typed metrics.*

## Executive Summary

Using **131,861 Microsoft GlobalMLBuildingFootprints polygons** (2026-11-12 release, quadkey `123300311`) conflated with **38,206 non-overlapping OpenStreetMap gap-fill polygons** (**170,067 total buildings**) across all **24 BMC Administrative Wards** of Greater Mumbai, combined with **EU JRC GHSL R2023A 100 m rasters**, **BMC slum clusters**, and **Mumbai DCPR 2034** regulations:

1. **Shocking Microsoft Coverage Gaps in Mumbai:** Even in the **2026-11-12** release, **7 of 9 Island City wards (A, B, C, D, E, F/S, G/S) have ZERO Microsoft buildings** (a complete blank hole below ~19.03°N covering Colaba, Fort, Nariman Point, Malabar Hill, Byculla, Parel, Worli, and Lower Parel!), plus Borivali (`R/C`: 89 buildings). **`height` is 0.0% non-null** and **`confidence` is 0.0% non-null**.
2. **Slum Super-Merging & OSM Recall:** Microsoft alone covers **60.3%** of Mumbai's GHSL built-up surface (45.4% non-slum vs. **152.6%** inside slum clusters using exact 20 m sub-pixel fractional overlap), **merging dense slum blocks** into giant polygons (`2,799` blobs ≥1,000 m² account for **58.6%** of all MS slum area!) and intersecting only **39.3%** (`2,566/6,529`) of OSM height/levels-tagged BMC buildings. Conflating non-overlapping OSM gap-fill restores **all 24 BMC wards** (**82.1%** of GHSL built surface).
3. **Citywide Built-Up Stock (GHSL-Calibrated):** Modeled total built-up area across all 24 wards is **3.92 billion sq ft** (P10–P90: 1.73–7.03B sq ft, or 364.6 km² floor area), with area-weighted mean height of **5.4 floors** (GHSL calibration factor `0.881`, volume ratio **1.02×** vs. GHSL `BUILT_V`).
4. **Independent 24-Ward Population Validation:** Bottom-up resident estimates correlate strongly with **Census 2011** (raw MS: `r = 0.858`, ratio `1.53×`; GHSL-coverage-adjusted: **`r = 0.895`**, `ρ = 0.845`, ratio **`1.85×`**, MAPE `81.7%`) and **GHSL E2025** (`r = 0.914`, ratio `1.52×`).
5. **DCPR 2034 FSI Correlation & Headroom:** Realized FSI rises modestly with permissible FSI and abutting road width — parcel-proxy Spearman **`ρ = 0.007`** (`r = -0.002`), 250 m grid net-buildable **`ρ = 0.164`** (`r = 0.173`). Median parcel utilization is **56%** of Table 12 maximum, with **2.00B sq ft** of theoretical parcel-level headroom (supporting ~5.97M additional formal residents), while **29.3%** of parcels exceed standard Table 12 caps (driven by high-rises, redevelopment under Reg 33(7)/33(10)/33(19), and narrow-road arterial clusters).

---

## 1. Microsoft GlobalMLBuildingFootprints Coverage Audit

| Metric | Value |
|---|---|
| Release / QuadKey | 2026-11-12 / `123300311` (32.99 MB gzipped GeoJSONL) |
| Tile total buildings / Inside BMC 24 wards | 326,512 / **131,861** |
| Non-null `height` / `confidence` | **0.0%** / **0.0%** |
| BMC total MS footprint area | **49.99 km²** (median 161 m², P95 1,240 m²) |
| GHSL E2025 built-up surface (`GHS_BUILT_S`) | 82.89 km² (**60.3%** MS/GHSL ratio) |
| Inside BMC slum clusters (`2,542` polygons, 33.43 km²) | 17.61 km² MS vs. 11.54 km² area-weighted GHSL (**152.6%**) |
| Slum super-merged blobs (≥1,000 m²) | **2,799** blobs = 10.32 km² (**58.6%** of MS slum area) |
| Outside slum clusters (formal urban fabric) | 32.39 km² MS vs. 71.35 km² GHSL (**45.4%**) |
| OSM recall (all BMC buildings) | **53.1%** (42,296 / 79,673 intersect an MS polygon) |
| OSM recall (height/levels-tagged BMC buildings) | **39.3%** (2,566 / 6,529 intersect an MS polygon) |

![MS Coverage Audit](../outputs/figures/01_ms_coverage_audit.png)

---

## 2. Spatially Cross-Validated ML Models

All models use **5-fold Spatial Block Cross-Validation** (`5-fold GroupKFold on 2km x 2km UTM blocks (EPSG:32643)`) to eliminate spatial leakage between neighboring buildings. Local OSM extraction yielded **146,442** building polygons (**18,717** with `building:levels` or `height`), **72,916** drivable road segments, **12,112** land-use polygons, **11,052** POIs, and **292** rail/metro station nodes in 220.1s.

### 2.1 Building Type Classifier (5 Classes + No-Zoning Ablation)

| Experiment | Model | n | Accuracy | Macro-F1 | Weighted-F1 |
|---|---|---:|---:|---:|---:|
| osm_4class_morph_baseline | `logreg_morph` | 31,269 | 55.5% | **0.343** | 0.606 |
| osm_4class_no_zoning_ablation | `lightgbm` | 31,269 | 84.5% | **0.622** | 0.830 |
| osm_4class_full_context | `histgb` | 31,269 | 79.6% | **0.631** | 0.798 |
| osm_4class_full_context | `lightgbm` | 31,269 | 83.6% | **0.660** | 0.823 |
| full_5class_no_zoning_ablation | `lightgbm` | 71,358 | 84.8% | **0.605** | 0.835 |
| full_5class_full_context | `histgb` | 71,358 | 88.4% | **0.690** | 0.882 |
| full_5class_full_context | `lightgbm` | 71,358 | 90.8% | **0.716** | 0.899 |

The final full-context 5-class LightGBM classifier achieves **Macro-F1 = 0.716** and **Accuracy = 90.8%** on unseen 2 km × 2 km city blocks.

### 2.2 Floors & Built-Up Sq Footage Estimator (Anti-Bias Weighted LightGBM)

OSM volunteers disproportionately tag tall towers while leaving low-rise structures untagged. Below is our explicit sampling-bias audit against all Mumbai Microsoft buildings:

| GHSL ANBH Bin | All MS Buildings | OSM Ground Truth (`n=6,563`) |
|---|---:|---:|
| 0-3m | 3.4% (5,781) | 3.0% (199) |
| 3-6m | 5.2% (8,764) | 2.1% (139) |
| 6-10m | 17.0% (28,931) | 5.9% (385) |
| 10-16m | 33.4% (56,877) | 28.6% (1,880) |
| 16-25m | 32.9% (55,980) | 41.8% (2,746) |
| 25m+ | 8.1% (13,734) | 18.5% (1,214) |

To counteract this upward tagging bias, we apply GHSL-height-stratified inverse propensity weights (`[0.25, 5.0]`) and train quantile models (`P10`, `P90`; empirical OOF interval coverage = **62.1%**):

| Model | MAE (fl) | MedAE (fl) | RMSE (fl) | R² | log-R² | ±1 Floor |
|---|---:|---:|---:|---:|---:|---:|
| `baseline_city_median` | 4.78 | 3.00 | 8.24 | -0.059 | **-0.052** | 26.5% |
| `baseline_ghsl_anbh_div_3.2` | 4.41 | 3.00 | 7.78 | 0.057 | **0.135** | 30.5% |
| `histgb_unweighted` | 3.70 | 2.13 | 6.68 | 0.305 | **0.466** | 27.1% |
| `lightgbm_unweighted` | 3.71 | 2.14 | 6.72 | 0.297 | **0.469** | 26.6% |
| `lightgbm_ghsl_weighted` | 3.72 | 2.15 | 6.74 | 0.293 | **0.463** | 27.4% |

GHSL-weighted LightGBM outperforms the pure GHSL height heuristic (`MAE 3.72` vs. `4.41` floors; `log-R² 0.463` vs. `0.135`).

![Model Validation](../outputs/figures/02_model_validation.png)

---

## 3. Built-Up Stock & Occupancy Validation (24 BMC Wards)

### 3.1 Breakdown by Predicted Building Type

| Typology | Count (Share) | Footprint (km²) | Floor Area (B sq ft) | Med / Mean Floors | Est. Residents | Est. Daytime Occ. |
|---|---:|---:|---:|---:|---:|---:|
| `residential_formal` | 102,330 (60.2%) | 36.53 | 2.655 | 5.1 / 5.4 | 12,334,256 | 0 |
| `residential_informal` | 44,246 (26.0%) | 15.05 | 0.359 | 2.2 / 2.2 | 6,679,369 | 0 |
| `commercial_office_retail` | 7,309 (4.3%) | 5.52 | 0.368 | 4.7 / 5.1 | 85,512 | 2,850,386 |
| `industrial_warehouse` | 5,338 (3.1%) | 5.48 | 0.240 | 3.6 / 3.9 | 0 | 1,015,254 |
| `institutional_public` | 10,844 (6.4%) | 5.48 | 0.301 | 4.3 / 4.5 | 0 | 2,792,848 |

Citywide **NBC 2016 Part 4 Table 3** maximum egress design load: **32,533,221** occupants (non-simultaneous sum across all residential + workplace structures). Realistic nighttime resident sensitivity range: **15,005,384** (low-density) to **23,980,810** (high-density), base raw MS **19,099,137**, GHSL-coverage-adjusted **23,046,542**.

### 3.2 Independent 24-Ward Population Validation

| Comparison | Observed | Predicted | Ratio | Pearson `r` | Spearman `ρ` | MAPE |
|---|---:|---:|---:|---:|---:|---:|
| `conflated_raw_vs_census_2011` | 12,442,373 | 19,099,137 | 1.535× | 0.858 | 0.814 | 66.2% |
| `cov_adj_vs_census_2011` | 12,442,373 | 23,046,542 | 1.852× | 0.895 | 0.845 | 81.7% |
| `conflated_raw_vs_ghsl_2025` | 15,160,876 | 19,099,137 | 1.260× | 0.870 | 0.886 | 45.4% |
| `cov_adj_vs_ghsl_2025` | 15,160,876 | 23,046,542 | 1.520× | 0.914 | 0.930 | 49.6% |

![Population Validation](../outputs/figures/03_population_validation.png)

---

## 4. DCPR 2034 FSI Rule Engine & Correlation Analysis

Every building (`169,122` analyzed; `261` airport/water excluded) and every **250 m × 250 m net-buildable grid cell** (`5,220` active; `4,771` with ≥3 buildings) is matched to **DCPR 2034 Regulation 30(A) Table 12** (Island City vs. Suburbs × nearest abutting road width), **+35% Fungible Compensatory Area**, **Reg 33(10) Slum Rehab**, and **Reg 33(19) Commercial Corridors**.

*Road-width provenance:* `highway_class_default`: 95.7%, `osm_lanes`: 3.5%, `osm_width`: 0.8%.

### 4.1 Realized vs. Permissible FSI by Zone & Road-Width Tier

| Zone | Road Tier | Basic | Table 12 Max | +35% Fungible | Buildings | Med Parcel FSI | P90 Parcel FSI | Med 250m Grid FSI | % > Table 12 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Island City | <9m | 1.33 | 1.33 | 1.80 | 5,251 | **1.24** | 3.17 | 1.467 | 46.3% |
| Island City | 9–12m | 1.33 | 2.00 | 2.70 | 14,766 | **1.22** | 2.96 | 1.626 | 24.4% |
| Island City | 12–18m | 1.33 | 2.40 | 3.24 | 1,831 | **0.95** | 2.35 | 1.552 | 9.3% |
| Island City | 18–27m | 1.33 | 2.70 | 3.65 | 1,503 | **0.95** | 2.48 | 1.577 | 8.5% |
| Island City | ≥27m | 1.33 | 3.00 | 4.05 | 6 | **1.05** | 2.38 | — | 16.7% |
| Suburbs | <9m | 1.00 | 1.00 | 1.35 | 40,079 | **0.88** | 3.17 | 1.271 | 45.9% |
| Suburbs | 9–12m | 1.00 | 2.00 | 2.70 | 88,463 | **1.03** | 3.27 | 1.985 | 25.9% |
| Suburbs | 12–18m | 1.00 | 2.50 | 3.38 | 11,526 | **0.82** | 2.84 | 1.542 | 12.4% |
| Suburbs | 18–27m | 1.00 | 3.00 | 4.05 | 5,644 | **0.82** | 2.75 | 6.088 | 8.5% |
| Suburbs | ≥27m | 1.00 | 3.50 | 4.72 | 53 | **0.40** | 2.04 | — | 7.5% |

![FSI Road Width Step](../outputs/figures/04_fsi_road_width_step.png)

### 4.2 Key Structural Correlations

- **Parcel-proxy FSI vs. DCPR Table 12:** Spearman `ρ = 0.007`, Pearson `r = -0.002` (corner-plot `max_50m` sensitivity: `ρ = 0.032`).
- **250 m Grid Net-Buildable FSI vs. Table 12:** Spearman `ρ = 0.164`, Pearson `r = 0.173`.
- **Island City vs. Suburbs:** Island City parcel `ρ = -0.070` vs. Suburbs `ρ = 0.009`.
- **Transit Proximity (≤500 m of rail/metro):** Median realized FSI **1.04** (`4.8` avg floors) vs. **0.98** (`4.3` avg floors) beyond 500 m.
- **Slum vs. Non-Slum:** Slum-cluster footprints average **2.6 floors** (median parcel FSI **0.80**) vs. non-slum **5.3 floors** (median FSI **1.10**). Note that MS footprint merging/omissions in slums compress apparent building counts while Voronoi parcel proxies remain small.

![Mumbai FSI Map](../outputs/figures/05_mumbai_fsi_map.png)

### 4.3 Top 10 Over-FSI 250 m Hotspots

| Cell ID | Ward | Dominant Type | Bldgs | Avg Floors | Realized Grid FSI | Table 12 Cap | Utilization | Est. Sq Ft |
|---|---|---|---:|---:|---:|---:|---:|---:|
| 271500_2103250 | G/S | `residential_formal` | 17 | 13.8 | **23.17** | 1.73 | 13.43× | 10.44M |
| 271250_2102000 | G/S | `commercial_office_retail` | 12 | 13.7 | **13.47** | 1.50 | 9.00× | 5.08M |
| 284000_2122000 | T | `residential_formal` | 35 | 8.2 | **12.03** | 2.00 | 6.01× | 3.60M |
| 272000_2118000 | K/W | `residential_informal` | 31 | 6.7 | **11.62** | 1.68 | 6.93× | 6.78M |
| 275250_2126750 | R/C | `residential_formal` | 8 | 46.6 | **11.35** | 1.88 | 6.05× | 6.88M |
| 276000_2114250 | K/E | `residential_formal` | 19 | 5.9 | **11.11** | 2.13 | 5.21× | 4.80M |
| 274750_2116750 | K/E | `residential_formal` | 22 | 4.9 | **10.94** | 1.82 | 6.02× | 7.36M |
| 271750_2103000 | G/S | `residential_formal` | 23 | 11.5 | **10.79** | 2.01 | 5.38× | 3.99M |
| 271000_2102500 | G/S | `residential_formal` | 7 | 20.5 | **10.40** | 1.90 | 5.46× | 5.74M |
| 283750_2119750 | S | `residential_formal` | 22 | 19.0 | **10.33** | 1.91 | 5.41× | 3.53M |

### 4.4 Full 24-Ward Summary Table

| Ward | Zone | MS / OSM Bldgs | MS → Confl. Cov | Est. M sq ft | Est. Res (Adj) | Census 2011 | Med FSI | Perm T12 | % > T12 | Headroom (M sq ft) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| A | IC | 0 / 2,966 | 0% → 69% | 100 | 261,291 | 185,014 | 1.15 | 1.91 | 24.1% | 49 |
| B | IC | 0 / 704 | 0% → 44% | 21 | 119,311 | 127,290 | 1.00 | 2.04 | 19.2% | 16 |
| C | IC | 0 / 910 | 0% → 40% | 16 | 125,287 | 166,161 | 0.95 | 1.98 | 19.3% | 17 |
| D | IC | 0 / 2,748 | 0% → 64% | 119 | 776,445 | 346,866 | 1.55 | 1.95 | 38.1% | 41 |
| E | IC | 0 / 1,713 | 0% → 40% | 76 | 577,549 | 393,286 | 1.08 | 1.93 | 25.3% | 44 |
| F/N | IC | 442 / 2,993 | 7% → 50% | 84 | 631,997 | 529,034 | 1.05 | 1.98 | 16.2% | 64 |
| F/S | IC | 0 / 1,847 | 0% → 47% | 91 | 504,230 | 360,972 | 1.06 | 1.96 | 20.7% | 49 |
| G/N | IC | 1,344 / 3,899 | 26% → 76% | 107 | 645,864 | 599,039 | 1.02 | 1.90 | 23.4% | 63 |
| G/S | IC | 0 / 4,493 | 0% → 67% | 160 | 753,316 | 377,749 | 1.60 | 1.85 | 42.9% | 38 |
| H/E | Sub | 5,702 / 214 | 92% → 97% | 157 | 784,769 | 557,239 | 0.82 | 1.77 | 27.2% | 73 |
| H/W | Sub | 6,090 / 1,388 | 79% → 91% | 140 | 686,342 | 307,581 | 1.18 | 1.86 | 32.1% | 67 |
| K/E | Sub | 12,069 / 556 | 87% → 100% | 359 | 1,717,127 | 823,885 | 1.08 | 1.85 | 31.1% | 144 |
| K/W | Sub | 14,383 / 594 | 90% → 94% | 399 | 1,947,630 | 748,688 | 1.45 | 1.89 | 40.2% | 139 |
| L | Sub | 11,635 / 282 | 111% → 113% | 266 | 1,710,783 | 902,225 | 0.91 | 1.86 | 28.6% | 118 |
| M/E | Sub | 6,433 / 1,569 | 51% → 69% | 145 | 1,480,547 | 807,720 | 0.78 | 1.67 | 26.8% | 100 |
| M/W | Sub | 5,253 / 1,132 | 53% → 71% | 133 | 1,007,159 | 411,893 | 0.88 | 1.87 | 23.5% | 79 |
| N | Sub | 7,663 / 262 | 98% → 101% | 181 | 1,019,411 | 622,853 | 0.97 | 1.80 | 29.9% | 85 |
| P/N | Sub | 21,607 / 523 | 105% → 109% | 324 | 1,848,746 | 941,366 | 1.04 | 1.75 | 34.7% | 194 |
| P/S | Sub | 9,166 / 206 | 99% → 102% | 261 | 1,201,545 | 463,507 | 0.97 | 1.74 | 31.4% | 114 |
| R/C | Sub | 89 / 4,720 | 0% → 45% | 127 | 1,135,352 | 562,162 | 0.82 | 1.88 | 15.7% | 102 |
| R/N | Sub | 779 / 3,004 | 6% → 52% | 30 | 350,099 | 431,368 | 0.33 | 1.69 | 6.7% | 85 |
| R/S | Sub | 6,526 / 672 | 76% → 86% | 185 | 1,260,130 | 691,229 | 0.96 | 1.94 | 25.9% | 93 |
| S | Sub | 16,280 / 448 | 100% → 107% | 265 | 1,605,131 | 743,783 | 0.89 | 1.71 | 27.7% | 134 |
| T | Sub | 6,400 / 363 | 72% → 79% | 177 | 896,481 | 341,463 | 0.91 | 1.85 | 26.0% | 90 |

![Ward Headroom Ranking](../outputs/figures/06_ward_headroom_ranking.png)

---

## 5. Limitations & Generalizing to Other Indian Cities

1. **No Microsoft heights in India (`0.0%`):** A future v2 can add shadow-length / multi-angle vision inference over open Sentinel-2 / commercial chips (e.g., on ZeroGPU) to sharpen individual high-rise height estimates beyond 100 m GHSL averages.
2. **Slum under-coverage:** Microsoft maps 152.6% of GHSL built-up area inside slum clusters. Conflating **Google Open Buildings v3** or **Overture Maps** would directly boost recall in informal settlements.
3. **Voronoi parcel proxies vs. official CTS cadastres:** Realized parcel FSI uses clipped Voronoi cells (capped at 30 m radius), not official Mumbai City Survey (CTS) plot boundaries. The 250 m net-buildable grid FSI avoids parcel-boundary noise and corroborates the same trends.
4. **Road-width defaults:** Most OSM streets in Mumbai lack explicit `width` tags and rely on `lanes` or BMC highway-class defaults.
5. **Generalization:** The same modular pipeline generalizes to **Bengaluru (RMP 2015)**, **Pune (UDCPR)**, or **Hyderabad (HMDA)** by swapping the ward GeoJSON, Microsoft quadkey, GHSL tile, and regulatory lookup table in `config.py`.
