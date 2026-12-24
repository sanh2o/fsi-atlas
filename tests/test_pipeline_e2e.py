import pytest
"""End-to-end validation tests for FSIAtlas Greater Mumbai pipeline outputs."""

import json
import numpy as np
import pandas as pd

from fsiatlas.config import DOCS_DIR, FIG_DIR, OUT_DIR, PROC_DIR, WEB_DATA_DIR, WEB_DIR

pytestmark = pytest.mark.skipif(not (PROC_DIR / "ingest_stats.json").exists(), reason="Local 792 MB processed data excluded from public repo")


def test_ingest_stats():
    p = PROC_DIR / "ingest_stats.json"
    assert p.exists()
    data = json.loads(p.read_text())
    assert data["microsoft"]["bmc_buildings_kept"] > 100_000
    assert data["bmc"]["bmc_wards_count"] == 24
    assert data["osm"]["osm_buildings_with_levels_or_height"] >= 1500
    assert data["ghsl_clip"]["built_s"]["pos_pixels"] > 10_000


def test_scored_buildings_integrity():
    df = pd.read_parquet(PROC_DIR / "mumbai_buildings_scored.parquet")
    assert len(df) > 100_000
    assert df["ward"].nunique() == 24
    for col in ("footprint_m2", "pred_floors_p10", "pred_floors_p50", "pred_floors_p90", "est_floor_area_m2", "est_sqft", "realized_fsi_parcel", "fsi_max_table12"):
        assert df[col].notna().all(), f"NaNs found in {col}"
        assert (df[col] > 0).all(), f"Non-positive values found in {col}"
    assert (df["pred_floors_p10"] <= df["pred_floors_p50"] + 1e-4).all()
    assert (df["pred_floors_p50"] <= df["pred_floors_p90"] + 1e-4).all()
    assert (df["plot_area_proxy_m2"] >= df["footprint_m2"] - 1e-3).all()


def test_model_metrics_beat_baselines():
    m = json.loads((OUT_DIR / "model_metrics.json").read_text())
    assert m["floors"]["n_train"] >= 1500
    by_name = {x["model"]: x for x in m["floors"]["cv_models"]}
    assert by_name["lightgbm_ghsl_weighted"]["log_r2_floors"] > by_name["baseline_ghsl_anbh_div_3.2"]["log_r2_floors"]
    assert by_name["lightgbm_ghsl_weighted"]["mae_floors"] < by_name["baseline_city_median"]["mae_floors"]
    # Physically plausible citywide volume vs GHSL (coverage-adjusted)
    vr = m["floors"]["volume_consistency"]["volume_ratio_ms_to_ghsl_coverage_adj"]
    assert 0.35 <= vr <= 2.5, f"Implausible volume ratio {vr}"
    assert m["typology"]["best_full_5class"]["macro_f1"] > 0.45


def test_occupancy_validation_24_wards():
    occ = json.loads((OUT_DIR / "occupancy_validation.json").read_text())
    wdf = pd.read_csv(OUT_DIR / "ward_summary.csv")
    assert len(wdf) == 24
    v_adj = next(x for x in occ["validations_24_wards"] if x["comparison"] == "cov_adj_vs_census_2011")
    assert v_adj["pearson_r"] > 0.6
    assert v_adj["spearman_rho"] > 0.6
    assert abs(wdf["census_2011_pop"].sum() - 12_442_373) < 10


def test_fsi_analysis_outputs():
    fsi = json.loads((OUT_DIR / "fsi_analysis.json").read_text())
    assert fsi["n_buildings_analyzed"] > 100_000
    assert fsi["n_grid_cells_active"] > 3000
    assert fsi["correlations"]["grid_250m_all_vs_table12"]["spearman_rho"] is not None
    assert fsi["correlations"]["parcel_all_vs_table12"]["spearman_rho"] is not None


def test_figures_report_and_web_assets():
    expected_figs = [
        "01_ms_coverage_audit.png",
        "02_model_validation.png",
        "03_population_validation.png",
        "04_fsi_road_width_step.png",
        "05_mumbai_fsi_map.png",
        "06_ward_headroom_ranking.png",
    ]
    for fn in expected_figs:
        p = FIG_DIR / fn
        assert p.exists() and p.stat().st_size > 30_000, f"Missing/tiny figure: {p}"
    assert (DOCS_DIR / "REPORT.md").exists() and (DOCS_DIR / "REPORT.md").stat().st_size > 4000
    assert (WEB_DIR / "index.html").exists()
    grid_j = json.loads((WEB_DATA_DIR / "mumbai_grid.json").read_text())
    sum_j = json.loads((WEB_DATA_DIR / "mumbai_summary.json").read_text())
    assert len(grid_j["cells"]) > 3000
    assert len(sum_j["wards"]) == 24
