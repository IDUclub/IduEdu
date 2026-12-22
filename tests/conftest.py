from pathlib import Path

import pytest

NETWORK_ONLY_TEST_MODULES = {
    "test_graph_builders_network.py",
    "test_matrix_network.py",
}

# The test territory and its OSM data, read when Overpass is unavailable (see data/README.md).
TERRITORY_OSM_ID = 1114252
TERRITORY_PBF = Path(__file__).parent / "data" / f"osm_{TERRITORY_OSM_ID}.osm.pbf"


def pytest_addoption(parser):
    parser.addoption(
        "--run-network",
        action="store_true",
        default=False,
        help="run tests on real OSM data, which may call Overpass",
    )
    parser.addoption(
        "--osm-source",
        choices=("auto", "overpass", "pbf"),
        default="auto",
        help="OSM data for network tests: Overpass, the file of the test territory in tests/data, "
        "or Overpass with the file as a fallback when Overpass does not answer (auto, the default)",
    )


def pytest_ignore_collect(collection_path, config):
    if config.getoption("--run-network"):
        return False
    return collection_path.name in NETWORK_ONLY_TEST_MODULES


def pytest_collection_modifyitems(config, items):
    if config.getoption("--run-network"):
        return

    skip_network = pytest.mark.skip(reason="need --run-network option to run")
    for item in items:
        if "network" in item.keywords:
            item.add_marker(skip_network)


def _overpass_available() -> bool:
    """One tiny query: True when the configured Overpass instance answers it."""
    import requests

    from iduedu import config

    try:
        response = requests.post(
            config.overpass_url,
            data={"data": "[out:json][timeout:20];node(1);out ids;"},
            timeout=30,
            headers={"User-Agent": config.user_agent},
            proxies=config.proxies,
            verify=config.verify_ssl,
        )
    except requests.RequestException:
        return False
    return response.status_code == 200


@pytest.fixture(scope="session")
def territory_osm_id():
    return TERRITORY_OSM_ID  # OSM ID for https://www.openstreetmap.org/relation/1114252


_OSM_SOURCE = pytest.StashKey[tuple[str, str | None]]()


def _network_osm_source(pytest_config) -> tuple[str, str | None]:
    """Decide once per run where network tests read OSM data.

    Returns ``("overpass", None)`` or ``("pbf", path)``. With ``--osm-source=auto`` the file of the test
    territory is read only when Overpass does not answer. An OSM file selected through ``IDUEDU_OSM_SOURCE=pbf``
    is kept as it is.
    """
    if _OSM_SOURCE in pytest_config.stash:
        return pytest_config.stash[_OSM_SOURCE]

    from iduedu import config

    choice = pytest_config.getoption("--osm-source")
    if config.osm_source == "pbf":
        decision = ("pbf", config.pbf_path)
        print(f"\n OSM data from {config.pbf_path} \n")
    elif choice == "overpass" or (choice == "auto" and _overpass_available()):
        decision = ("overpass", None)
        print(f"\n OSM data from Overpass {config.overpass_url} \n")
    else:
        decision = ("pbf", str(TERRITORY_PBF))
        print(f"\n Overpass is not used; OSM data from {TERRITORY_PBF} \n")
    pytest_config.stash[_OSM_SOURCE] = decision
    return decision


@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_protocol(item, nextitem):  # pylint: disable=unused-argument
    """Run each network test, with its fixture setup and teardown, on the chosen OSM source.

    The switch to the PBF file covers only network tests: unit tests in the same run keep the default source
    and their mocked Overpass responses.
    """
    if "network" not in item.keywords or item.get_closest_marker("skip"):
        yield
        return
    from iduedu import config, use_pbf

    kind, value = _network_osm_source(item.config)
    if kind != "pbf" or config.osm_source == "pbf":
        yield
        return
    with use_pbf(value):
        yield


@pytest.fixture(scope="session")
def osm_source(request):
    """``"overpass"`` or the path of the OSM file the network tests read."""
    kind, value = _network_osm_source(request.config)
    return value if kind == "pbf" else kind


@pytest.fixture(scope="session")
def bounds(territory_osm_id):
    from iduedu import get_4326_boundary

    print(f"\n Downloading boundary {territory_osm_id} \n")
    return get_4326_boundary(osm_id=territory_osm_id)


@pytest.fixture(scope="session")
def intermodal_graph(bounds):
    from iduedu import get_intermodal_graph

    print("\n Downloading intermodal graph for bounds \n")
    return get_intermodal_graph(territory=bounds)
