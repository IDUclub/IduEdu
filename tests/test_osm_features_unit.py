# pylint: disable=redefined-outer-name, protected-access, unused-argument
"""get_osm_features: tag requests, the Overpass query, element geometries and the pbf source.

Every OSM file here is synthetic and written into ``tmp_path``; Overpass is mocked, no network is used.
"""

import pytest
from shapely import LineString, MultiLineString, MultiPolygon, Point, Polygon, box
from shapely.errors import GEOSException

from iduedu import _rust, config, get_osm_features
from iduedu.osm_pbf.reader import SPLIT_WRITING_PROGRAM
from iduedu.overpass import downloaders, features
from iduedu.overpass.features import elements_to_gdf, overpass_features_query, tags_to_any_of

pytestmark = pytest.mark.unit

POLY = box(30.300, 59.930, 30.320, 59.940)


@pytest.fixture(autouse=True)
def _isolated_config(monkeypatch):
    monkeypatch.setattr(config, "osm_source", "overpass")
    monkeypatch.setattr(config, "pbf_path", None)
    monkeypatch.setattr(config, "overpass_date", None)
    monkeypatch.setattr(config, "enable_tqdm_bar", False)


# ---------------------------------------------------------------------------
# Tag requests
# ---------------------------------------------------------------------------


def test_tags_to_any_of_follows_the_osmnx_convention():
    got = tags_to_any_of({"building": True, "amenity": ["school", "kindergarten"], "shop": "bakery", "x": False})
    assert got == [
        [("building", "exists", None, False)],
        [("amenity", "=", "school", False)],
        [("amenity", "=", "kindergarten", False)],
        [("shop", "=", "bakery", False)],
    ]


def test_tags_to_any_of_parses_overpass_filters():
    got = tags_to_any_of(filters='["shop"]["name"~"^A",i][!"disused"]')
    assert got == [[("shop", "exists", None, False), ("name", "~", "^A", True), ("disused", "absent", None, False)]]
    assert tags_to_any_of({"a": "1"}, ['["b"]', '["c"!="2"]']) == [
        [("a", "=", "1", False)],
        [("b", "exists", None, False)],
        [("c", "!=", "2", False)],
    ]


def test_nothing_requested():
    assert not tags_to_any_of()
    with pytest.raises(ValueError, match="tags or filters"):
        get_osm_features(territory=POLY, tags={"building": False})


def test_numbers_are_compared_as_text():
    assert tags_to_any_of({"building:levels": 5}) == [[("building:levels", "=", "5", False)]]


# ---------------------------------------------------------------------------
# Overpass query
# ---------------------------------------------------------------------------


def test_multipolygon_is_searched_part_by_part():
    far = box(30.400, 59.930, 30.410, 59.940)
    query = overpass_features_query(MultiPolygon([POLY, far]), [[("shop", "exists", None, False)]])
    parts = [downloaders._poly_to_overpass(part) for part in (POLY, far)]
    assert query.endswith("".join(f'nwr["shop"](poly:"{p}");' for p in parts) + ");\nout geom;")


def test_overpass_query_has_one_nwr_statement_per_group():
    any_of = [[("building", "exists", None, False)], [("name", "~", 'a"b', True), ("shop", "absent", None, False)]]
    query = overpass_features_query(POLY, any_of)
    poly = downloaders._poly_to_overpass(POLY)
    assert query.startswith(config.overpass_header)
    assert query.endswith(
        f'\n(nwr["building"](poly:"{poly}");nwr["name"~"a\\"b",i][!"shop"](poly:"{poly}"););\nout geom;'
    )


class _FakeResponse:
    def __init__(self, payload):
        self._payload = payload

    def json(self):
        return self._payload


def test_get_osm_features_from_overpass(monkeypatch):
    queries = []
    bench = {"type": "node", "id": 1, "lat": 59.935, "lon": 30.31, "tags": {"a": "b"}}

    def _fake_request(method, overpass_url, params=None, data=None, timeout=None, **kwargs):
        queries.append((method, data["data"]))
        return _FakeResponse({"elements": [bench]})

    monkeypatch.setattr(downloaders, "_overpass_request", _fake_request)
    monkeypatch.setattr(features, "cache_load", lambda prefix, key_src: None)
    monkeypatch.setattr(features, "cache_save_async", lambda prefix, key_src, obj: None)

    got = get_osm_features(territory=POLY, tags={"a": "b"})
    assert queries == [("POST", overpass_features_query(POLY, [[("a", "=", "b", False)]]))]
    assert list(got.columns) == ["osm_type", "osm_id", "a", "geometry"]
    assert got.crs.to_epsg() == 4326
    assert got.geometry.iloc[0].equals(Point(30.31, 59.935))


# ---------------------------------------------------------------------------
# Geometries
# ---------------------------------------------------------------------------


def _geom(coords):
    return [{"lon": x, "lat": y} for x, y in coords]


SQUARE = [(0, 0), (1, 0), (1, 1), (0, 1), (0, 0)]
HOLE = [(0.4, 0.4), (0.6, 0.4), (0.6, 0.6), (0.4, 0.6), (0.4, 0.4)]
BOW_TIE = [(0, 0), (1, 1), (1, 0), (0, 1), (0, 0)]


def test_elements_to_gdf_geometries():
    elements = [
        {"type": "node", "id": 1, "lat": 2.0, "lon": 1.0, "tags": {"amenity": "bench"}},
        {"type": "way", "id": 10, "geometry": _geom(SQUARE), "tags": {"building": "yes"}},
        {"type": "way", "id": 11, "geometry": _geom(SQUARE), "tags": {"highway": "footway"}},
        {"type": "way", "id": 12, "geometry": _geom(SQUARE), "tags": {"building": "yes", "area": "no"}},
        {"type": "way", "id": 13, "geometry": _geom(SQUARE), "tags": {"natural": "coastline"}},
        {"type": "way", "id": 14, "geometry": _geom(SQUARE), "tags": {"highway": "pedestrian", "area": "yes"}},
        {"type": "way", "id": 15, "geometry": _geom([(0, 0), (1, 1)]), "tags": {"building": "yes"}},
        {
            "type": "relation",
            "id": 100,
            "tags": {"type": "multipolygon", "landuse": "park"},
            "members": [
                {"type": "way", "ref": 1, "role": "outer", "geometry": _geom(SQUARE[:3])},
                {"type": "way", "ref": 2, "role": "outer", "geometry": _geom(SQUARE[2:])},
                {"type": "way", "ref": 3, "role": "inner", "geometry": _geom(HOLE)},
                {"type": "node", "ref": 4, "role": "label", "lat": 0.5, "lon": 0.5},
            ],
        },
        {
            "type": "relation",
            "id": 101,
            "tags": {"type": "route", "route": "hiking"},
            "members": [{"type": "way", "ref": 5, "role": "", "geometry": _geom([(0, 0), (1, 1)])}],
        },
        {"type": "relation", "id": 102, "tags": {"type": "multipolygon"}, "members": []},
        {"type": "node", "id": 1, "lat": 2.0, "lon": 1.0, "tags": {"amenity": "bench"}},
        {"type": "node", "id": 2, "tags": {}},
    ]
    gdf = elements_to_gdf(elements)
    got = dict(zip(zip(gdf.osm_type, gdf.osm_id), gdf.geometry))
    assert list(got) == [
        ("node", 1),
        ("way", 10),
        ("way", 11),
        ("way", 12),
        ("way", 13),
        ("way", 14),
        ("way", 15),
        ("relation", 100),
        ("relation", 101),
    ]
    assert got[("node", 1)].equals(Point(1, 2))
    assert got[("way", 10)].equals_exact(Polygon(SQUARE), tolerance=0)
    assert got[("way", 14)].equals(Polygon(SQUARE))
    for line in [("way", 11), ("way", 12), ("way", 13)]:
        assert got[line].equals(LineString(SQUARE))
    assert got[("way", 15)].equals(LineString([(0, 0), (1, 1)]))
    assert got[("relation", 100)].equals(Polygon(SQUARE, [HOLE]))
    assert got[("relation", 101)].equals(MultiLineString([[(0, 0), (1, 1)]]))
    assert gdf.set_index("osm_id").loc[100, "landuse"] == "park"
    assert gdf.crs.to_epsg() == 4326


@pytest.mark.parametrize("rings", [[BOW_TIE], [BOW_TIE[:3], BOW_TIE[2:]]])
def test_elements_to_gdf_repairs_self_intersecting_relation(rings):
    relation = {
        "type": "relation",
        "id": 100,
        "tags": {"type": "multipolygon", "building": "yes"},
        "members": [{"type": "way", "role": "outer", "geometry": _geom(ring)} for ring in rings],
    }

    got = elements_to_gdf([relation]).geometry.iloc[0]

    assert isinstance(got, (Polygon, MultiPolygon))
    assert got.is_valid and got.area == pytest.approx(0.5)


@pytest.mark.parametrize("coords", [BOW_TIE, [*BOW_TIE, (-1, 0), (0, 0)]])
def test_elements_to_gdf_repairs_self_intersecting_area_way(coords):
    way = {"type": "way", "id": 10, "geometry": _geom(coords), "tags": {"building": "yes"}}

    got = elements_to_gdf([way]).geometry.iloc[0]

    assert isinstance(got, (Polygon, MultiPolygon))
    assert got.is_valid and got.area == pytest.approx(0.5)


def test_elements_to_gdf_warns_once_for_geos_errors(monkeypatch):
    relation = {
        "type": "relation",
        "id": 100,
        "tags": {"type": "multipolygon"},
        "members": [{"type": "way", "role": "outer", "geometry": _geom(SQUARE)}],
    }
    elements = [
        relation,
        {"type": "relation", "id": 101, "tags": {"type": "multipolygon"}, "members": []},
        {**relation, "id": 102},
        {"type": "way", "id": 10, "geometry": _geom(SQUARE), "tags": {"building": "yes"}},
    ]
    union = features.unary_union

    def _fail_on_square(polygons):
        if any(polygon.equals(Polygon(SQUARE)) for polygon in polygons):
            raise GEOSException("TopologyException")
        return union(polygons)

    monkeypatch.setattr(features, "unary_union", _fail_on_square)
    messages = []
    handler = config.logger.add(messages.append, level="WARNING")
    try:
        got = elements_to_gdf(elements)
    finally:
        config.logger.remove(handler)

    assert list(got.osm_id) == [10]
    assert got.geometry.iloc[0].equals_exact(Polygon(SQUARE), tolerance=0)
    assert [message.record["message"] for message in messages] == ["Skipped 2 OSM elements due to geometry errors."]


def test_elements_to_gdf_empty():
    gdf = elements_to_gdf([])
    assert list(gdf.columns) == ["osm_type", "osm_id", "geometry"]
    assert gdf.empty and gdf.crs.to_epsg() == 4326


# ---------------------------------------------------------------------------
# pbf source
# ---------------------------------------------------------------------------


def _ring(first_id, x0, y0, size):
    corners = [(x0, y0), (x0 + size, y0), (x0 + size, y0 + size), (x0, y0 + size)]
    return [(first_id + i, x, y, []) for i, (x, y) in enumerate(corners)]


@pytest.fixture
def features_pbf(tmp_path):
    nodes = [
        (1, 30.305, 59.935, [("amenity", "school")]),
        (2, 30.306, 59.936, [("amenity", "cafe")]),
        (3, 30.400, 59.935, [("amenity", "school")]),  # outside POLY
        (4, 30.307, 59.937, []),
    ]
    nodes += _ring(10, 30.310, 59.931, 0.002)  # building
    nodes += _ring(20, 30.302, 59.931, 0.006)  # park, outer ring
    nodes += _ring(30, 30.304, 59.933, 0.001)  # park, inner ring
    nodes.sort()
    ways = [
        (100, [10, 11, 12, 13, 10], [("building", "school")]),
        (101, [1, 4], [("highway", "footway")]),
        (200, [20, 21, 22, 23, 20], []),
        (201, [30, 31, 32, 33, 30], []),
    ]
    rels = [(300, [("w", 200, "outer"), ("w", 201, "inner")], [("type", "multipolygon"), ("leisure", "park")])]
    path = tmp_path / "features.osm.pbf"
    _rust.write_pbf(path, nodes, ways, rels)
    return path


@pytest.mark.rust
def test_get_osm_features_from_pbf(features_pbf, monkeypatch):
    def _fail(*args, **kwargs):
        raise AssertionError("Overpass must not be used in pbf mode")

    monkeypatch.setattr(downloaders, "_overpass_request", _fail)
    config.set_osm_source("pbf", path=features_pbf)

    got = get_osm_features(territory=POLY, tags={"amenity": "school", "building": True, "leisure": "park"})
    by_id = dict(zip(zip(got.osm_type, got.osm_id), got.geometry))
    assert set(by_id) == {("node", 1), ("way", 100), ("relation", 300)}
    assert by_id[("node", 1)].equals(Point(30.305, 59.935))
    assert isinstance(by_id[("way", 100)], Polygon)
    park = by_id[("relation", 300)]
    assert isinstance(park, Polygon) and len(park.interiors) == 1

    cafes = get_osm_features(territory=POLY, filters='["amenity"~"^caf"]')
    assert list(zip(cafes.osm_type, cafes.osm_id)) == [("node", 2)]


@pytest.mark.rust
def test_a_file_cut_by_split_by_polygons_logs_a_warning(tmp_path, monkeypatch):
    path = tmp_path / "cut.osm.pbf"
    _rust.write_pbf(path, [(1, 30.305, 59.935, [("shop", "bakery")])], [], [], writing_program=SPLIT_WRITING_PROGRAM)
    messages = []
    handler = config.logger.add(messages.append, level="WARNING")
    try:
        config.set_osm_source("pbf", path=path)
        got = get_osm_features(territory=POLY, tags={"shop": True})
    finally:
        config.logger.remove(handler)
    assert len(got) == 1
    assert any("split_by_polygons" in str(m) for m in messages)
