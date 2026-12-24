"""Unit tests for Mumbai DCPR 2034 FSI rules, OSM tag parsers, and occupancy norms."""

from fsiatlas.config import (
    ALL_WARDS,
    DCPR_FUNGIBLE_MULT,
    ISLAND_CITY_WARDS,
    NBC_2016_M2_PER_PERSON,
    SUBURB_WARDS,
    WARD_CENSUS_2011,
    dcpr_reg33_10_slum_fsi,
    dcpr_reg33_19_commercial_fsi,
    dcpr_table12_lookup,
)
from fsiatlas.ingest import (
    classify_osm_building,
    parse_height_m,
    parse_levels,
    parse_road_width_m,
)


def test_ward_partition_and_census():
    assert len(ISLAND_CITY_WARDS) == 9
    assert len(SUBURB_WARDS) == 15
    assert ISLAND_CITY_WARDS.isdisjoint(SUBURB_WARDS)
    assert len(ALL_WARDS) == 24
    assert set(WARD_CENSUS_2011.keys()) == ALL_WARDS
    total_pop = sum(WARD_CENSUS_2011.values())
    assert 12_400_000 < total_pop < 12_550_000


def test_dcpr_table12_island_city():
    assert dcpr_table12_lookup(6.0, True).max_table12 == 1.33
    assert dcpr_table12_lookup(9.0, True).max_table12 == 2.00
    assert dcpr_table12_lookup(11.9, True).max_table12 == 2.00
    assert dcpr_table12_lookup(12.0, True).max_table12 == 2.40
    assert dcpr_table12_lookup(18.0, True).max_table12 == 2.70
    assert dcpr_table12_lookup(27.0, True).max_table12 == 3.00
    assert dcpr_table12_lookup(45.0, True).basic == 1.33


def test_dcpr_table12_suburbs():
    assert dcpr_table12_lookup(6.0, False).max_table12 == 1.00
    assert dcpr_table12_lookup(9.5, False).max_table12 == 2.00
    assert dcpr_table12_lookup(15.0, False).max_table12 == 2.50
    assert dcpr_table12_lookup(20.0, False).max_table12 == 3.00
    assert dcpr_table12_lookup(30.0, False).max_table12 == 3.50
    assert dcpr_table12_lookup(30.0, False).basic == 1.00
    assert abs(dcpr_table12_lookup(30.0, False).max_table12 * DCPR_FUNGIBLE_MULT - 4.725) < 1e-6


def test_dcpr_special_regimes():
    assert dcpr_reg33_19_commercial_fsi(9.0) is None
    assert dcpr_reg33_19_commercial_fsi(12.0) == 3.0
    assert dcpr_reg33_19_commercial_fsi(18.0) == 4.0
    assert dcpr_reg33_19_commercial_fsi(30.0) == 5.0
    assert dcpr_reg33_10_slum_fsi(6.0) == 3.0
    assert dcpr_reg33_10_slum_fsi(15.0) == 4.0


def test_nbc_2016_factors():
    assert NBC_2016_M2_PER_PERSON["residential_formal"] == 12.5
    assert NBC_2016_M2_PER_PERSON["commercial_office_retail"] < 12.5


def test_parsers():
    assert parse_levels("12") == 12.0
    assert parse_levels("G+4") == 4.0
    assert parse_levels("invalid") is None
    assert abs(parse_height_m("30 ft") - 9.144) < 0.01
    assert parse_height_m("45.5 m") == 45.5
    assert parse_road_width_m({"width": "18"}, "residential") == (18.0, "osm_width")
    assert parse_road_width_m({"lanes": "4"}, "secondary") == (17.0, "osm_lanes")
    assert parse_road_width_m({}, "primary") == (24.0, "highway_class_default")
    assert classify_osm_building({"building": "apartments"}) == "residential_formal"
    assert classify_osm_building({"building": "yes"}) is None
    assert classify_osm_building({"building": "yes", "amenity": "school"}) == "institutional_public"
    assert classify_osm_building({"building": "warehouse"}) == "industrial_warehouse"
    assert classify_osm_building({"building": "office"}) == "commercial_office_retail"

