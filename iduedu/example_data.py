"""Example data: one district of Saint Petersburg, read from the repository or downloaded on first use."""

import hashlib
import os
import tempfile
from pathlib import Path
from typing import Literal

import geopandas as gpd
import requests

from iduedu._version import VERSION
from iduedu.config import config, use_pbf
from iduedu.graph.urban_graph import UrbanGraph
from iduedu.graph_builders.drive_walk_builders import get_walk_graph
from iduedu.graph_builders.intermodal_builders import get_intermodal_graph
from iduedu.overpass.downloaders import get_4326_boundary

ExampleName = Literal["graph", "walk", "boundary", "buildings", "osm"]

OSM_ID = 1114252  # Vasilyevsky Island, Saint Petersburg
URL = "https://raw.githubusercontent.com/IDUclub/IduEdu/{ref}/{path}"
TIMEOUT = 60  # seconds

# name -> path in the repository and SHA-256
FILES = {
    "osm": ("tests/data/osm_1114252.osm.pbf", "791aebc9236f2881d2c71afef6fec2421d6e2add335a84f0bee75d579fccb673"),
    "buildings": (
        "docs/examples/data/spb_buildings.parquet",
        "efa95f8df760ab4e5a0239bc74e7af8a21cde8ddd360f3c56ab22a81ae2246a1",
    ),
}
NAMES = ("graph", "walk", "boundary", "buildings", "osm")


def load_example(name: ExampleName = "graph") -> UrbanGraph | gpd.GeoDataFrame | Path:
    """Load example data of one district, Vasilyevsky Island in Saint Petersburg (OSM relation 1114252).

    The OpenStreetMap extract (0.8 MB) and the buildings (0.2 MB) are downloaded from the IduEdu repository on the
    first call and kept in the ``examples`` folder of the cache (``config.overpass_cache_dir``), so later calls work
    offline. The graphs are built from the extract by the installed version; Overpass is not used.

    Args:
        name: Which data to load:

            - ``"graph"``: intermodal graph, walking and public transport, clipped by the district;
            - ``"walk"``: walk graph of the same area;
            - ``"boundary"``: border of the district (EPSG:4326);
            - ``"buildings"``: 1258 buildings in the south-east of the island with ``resident_number``,
              ``living_area``, ``storeys_count`` and ``is_living`` (EPSG:4326); needs ``pyarrow``, which
              ``pip install "iduedu[examples]"`` installs together with matplotlib;
            - ``"osm"``: path of the ``.osm.pbf`` file, for :func:`use_pbf` or ``config.set_osm_source``.

    Returns:
        An ``UrbanGraph`` for the graphs, a GeoDataFrame for the border and the buildings, a ``Path`` for the
        extract. The data contain OpenStreetMap data, © OpenStreetMap contributors, ODbL.

    Raises:
        ValueError: If ``name`` is unknown.
        ConnectionError: If a file cannot be downloaded.

    Examples:
        >>> import iduedu
        >>> graph = iduedu.load_example("graph")
        >>> with iduedu.use_pbf(iduedu.load_example("osm")):
        ...     drive = iduedu.get_drive_graph(osm_id=1114252)
    """
    if name not in NAMES:
        raise ValueError(f"unknown example {name!r}; available: {', '.join(NAMES)}")
    if name == "osm":
        return _example_file(*FILES["osm"])
    if name == "buildings":
        return gpd.read_parquet(_example_file(*FILES["buildings"]))
    with use_pbf(_example_file(*FILES["osm"])):
        if name == "graph":
            return get_intermodal_graph(osm_id=OSM_ID, clip_by_territory=True)
        if name == "walk":
            return get_walk_graph(osm_id=OSM_ID, clip_by_territory=True)
        return gpd.GeoDataFrame({"osm_id": [OSM_ID]}, geometry=[get_4326_boundary(osm_id=OSM_ID)], crs=4326)


def _example_file(path: str, digest: str) -> Path:
    """The file from a source checkout, from the cache or, once, from the repository."""
    local = Path(__file__).resolve().parents[1] / path
    if local.is_file():
        return local
    folder = Path(config.overpass_cache_dir) / "examples"
    # the digest in the name: another version of IduEdu may come with another file; the end of the name stays
    cached = folder / f"{digest[:12]}_{Path(path).name}"
    if not cached.is_file():
        content = _download(path, digest)
        folder.mkdir(parents=True, exist_ok=True)
        # written under another name first, so an interrupted call leaves no half of a file
        with tempfile.NamedTemporaryFile(dir=folder, delete=False) as part:
            part.write(content)
        os.replace(part.name, cached)
    return cached.resolve()


def _download(path: str, digest: str) -> bytes:
    errors = []
    for ref in (f"v{VERSION}", "main"):
        url = URL.format(ref=ref, path=path)
        try:
            response = requests.get(url, timeout=TIMEOUT)
            response.raise_for_status()
        except requests.RequestException as exc:
            errors.append(f"{url}: {exc}")
            continue
        if hashlib.sha256(response.content).hexdigest() == digest:
            return response.content
        errors.append(f"{url}: the file differs from the one of IduEdu {VERSION}")
    raise ConnectionError("Example data cannot be downloaded. " + "; ".join(errors))
