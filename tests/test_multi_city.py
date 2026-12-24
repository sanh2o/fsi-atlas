import pytest
"""Tests for 5-city FSIAtlas regulatory rules and cross-city outputs."""

import json
import pandas as pd

from fsiatlas.cities import (
    ALL_CITY_SLUGS,
    bengaluru_rmp2015_lookup,
    chennai_tncdbr2019_lookup,
    hyderabad_go168_lookup,
    pune_udcpr_lookup,
)
from fsiatlas.config import DOCS_DIR, FIG_DIR, OUT_DIR


def test_city_regulatory_engines():
    assert pune_udcpr_lookup(6.0).fsi_max_cap == 2.0
    assert pune_udcpr_lookup(32.0).fsi_max_cap == 3.2
    assert pune_udcpr_lookup(12.0, dist_transit_m=200.0).fsi_max_cap == 4.0

    # Bengaluru dual lower-row rule
    assert bengaluru_rmp2015_lookup(24.0, plot_area_m2=300.0).fsi_max_cap == 1.75
    assert bengaluru_rmp2015_lookup(10.0, plot_area_m2=5000.0).fsi_max_cap == 1.75
    assert bengaluru_rmp2015_lookup(35.0, plot_area_m2=5000.0).fsi_max_cap == 3.25

    # Hyderabad uncapped envelope flag
    hyd = hyderabad_go168_lookup(20.0)
    assert hyd.is_uncapped_envelope is True
    assert hyd.fsi_max_cap == 5.5

    # Chennai TNCDBR 2019
    assert chennai_tncdbr2019_lookup(6.0).fsi_max_cap == 2.0
    assert abs(chennai_tncdbr2019_lookup(20.0).fsi_max_bonus - 3.25 * 1.50) < 1e-3


@pytest.mark.skipif(not (OUT_DIR / "cross_city_summary.json").exists(), reason="Local pipeline outputs excluded from public repo")
def test_cross_city_outputs():
    p = OUT_DIR / "cross_city_summary.json"
    assert p.exists()
    data = json.loads(p.read_text())
    assert data["city_count"] == 5
    slugs = [c["slug"] for c in data["cities"]]
    assert tuple(slugs) == ALL_CITY_SLUGS
    for c in data["cities"]:
        assert c["ms_audit"]["conflated_buildings"] > 30_000
        assert c["occupancy"]["ghsl_vol_r"] > 0.80
        assert c["fsi"]["n_grid_cells"] > 1000
        assert c["occupancy"]["total_billion_sqft"] > 0.5
    for fn in ("07_five_city_ms_audit.png", "08_five_city_fsi_regimes.png", "09_five_city_validation_headroom.png"):
        assert (FIG_DIR / fn).exists() and (FIG_DIR / fn).stat().st_size > 30_000
    assert (DOCS_DIR / "FIVE_CITY_REPORT.md").exists()
