import hashlib

import geopandas as gpd
import pytest
import requests

import iduedu
from iduedu import example_data, load_example
from iduedu.config import config


def test_files_match_their_digests():
    for path, digest in example_data.FILES.values():
        file = example_data._example_file(path, digest)
        assert hashlib.sha256(file.read_bytes()).hexdigest() == digest


def test_every_example_loads_without_changing_the_source():
    source = config.osm_source
    graph, walk, boundary = (load_example(name) for name in ("graph", "walk", "boundary"))
    assert graph.type == "intermodal" and {"walk", "bus", "boarding"} <= set(graph.edges_gdf["type"])
    assert walk.type == "walk" and len(walk.nodes_gdf) > 10_000
    assert boundary.crs.to_epsg() == 4326 and len(boundary) == 1
    assert load_example("osm").name.endswith(".osm.pbf")
    assert config.osm_source == source


def test_buildings():
    pytest.importorskip("pyarrow")
    buildings = load_example("buildings")
    assert isinstance(buildings, gpd.GeoDataFrame)
    assert buildings["resident_number"].sum() > 0


def test_unknown_name():
    with pytest.raises(ValueError, match="available: graph, walk"):
        load_example("moon")


class _Response:
    def __init__(self, content, status=200):
        self.content, self.status = content, status

    def raise_for_status(self):
        if self.status != 200:
            raise requests.HTTPError(str(self.status))


@pytest.fixture
def installed(monkeypatch, tmp_path):
    """The package as pip installs it: no repository around it, an empty cache."""
    site = tmp_path / "site-packages" / "iduedu"
    site.mkdir(parents=True)
    monkeypatch.setattr(example_data, "__file__", str(site / "example_data.py"))
    monkeypatch.setattr(config, "overpass_cache_dir", str(tmp_path / "cache"))
    return tmp_path


def test_download_once_then_from_the_cache(installed, monkeypatch):
    path, digest = example_data.FILES["osm"]
    content = (iduedu_root() / path).read_bytes()
    asked = []

    def get(url, timeout):
        asked.append(url)
        # the tag of the version does not exist yet, main has the file
        return _Response(content) if "/main/" in url else _Response(b"", 404)

    monkeypatch.setattr(example_data.requests, "get", get)
    first = load_example("osm")
    assert first == load_example("osm")
    assert len(asked) == 2 and f"/v{iduedu.__version__}/" in asked[0]
    assert first.read_bytes() == content and first.name == f"{digest[:12]}_osm_1114252.osm.pbf"
    assert [p.name for p in first.parent.iterdir()] == [first.name]


def test_changed_or_missing_file_is_an_error(installed, monkeypatch):
    def get(url, timeout):
        if "/main/" in url:
            return _Response(b"other")
        raise requests.ConnectionError("offline")

    monkeypatch.setattr(example_data.requests, "get", get)
    with pytest.raises(ConnectionError, match="offline.*differs"):
        load_example("osm")
    assert not (installed / "cache").exists()


def iduedu_root():
    return next(p for p in example_data.Path(iduedu.__file__).resolve().parents if (p / "tests").is_dir())
