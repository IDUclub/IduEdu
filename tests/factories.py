import zipfile
from pathlib import Path

import geopandas as gpd
import pandas as pd
from shapely.geometry import LineString, Point

from iduedu.graph.urban_graph import UrbanGraph

CRS = "EPSG:3857"


def write_gtfs_feed(directory: Path, tables: dict[str, str]) -> Path:
    """Write synthetic GTFS tables shared by builder and merge tests."""
    directory.mkdir(parents=True, exist_ok=True)
    for name, contents in tables.items():
        (directory / name).write_text(contents, encoding="utf-8")
    return directory


EXAMPLE_STOPS = {  # Vasilyevsky Island, the district of iduedu.load_example
    "P": ("Primorskaya", 59.9486, 30.2345),
    "S": ("Sredny Prospekt", 59.9445, 30.2620),
    "V": ("Vasileostrovskaya", 59.9427, 30.2783),
}


def write_example_feed(path: Path, *, route: str = "10", mode: int = 3, headway_min: int = 10) -> Path:
    """A GTFS archive with one line over three stops, there and back, from 7:00 to 21:00 on working days of 2026."""
    stops = [f"{stop},{name},{lat},{lon}" for stop, (name, lat, lon) in EXAMPLE_STOPS.items()]
    trips, times = [], []
    for direction, order in enumerate(("PSV", "VSP")):
        for start in range(7 * 60, 21 * 60, headway_min):
            trip = f"{direction}-{start}"
            trips.append(f"{route},weekday,{trip},{direction}")
            for position, stop in enumerate(order):
                clock = f"{(start + 6 * position) // 60:02d}:{(start + 6 * position) % 60:02d}:00"
                times.append(f"{trip},{clock},{clock},{stop},{position}")
    tables = {
        "agency": ["agency_id,agency_name,agency_url,agency_timezone", "A,Example,https://example.org,Europe/Moscow"],
        "stops": ["stop_id,stop_name,stop_lat,stop_lon", *stops],
        "routes": ["route_id,agency_id,route_short_name,route_long_name,route_type", f"{route},A,{route},,{mode}"],
        "calendar": [
            "service_id,monday,tuesday,wednesday,thursday,friday,saturday,sunday,start_date,end_date",
            "weekday,1,1,1,1,1,0,0,20260101,20261231",
        ],
        "trips": ["route_id,service_id,trip_id,direction_id", *trips],
        "stop_times": ["trip_id,arrival_time,departure_time,stop_id,stop_sequence", *times],
    }
    with zipfile.ZipFile(path, "w") as archive:
        for name, lines in tables.items():
            archive.writestr(f"{name}.txt", "\n".join(lines) + "\n")
    return path


def _nodes(coords: dict[int, tuple[float, float]]) -> gpd.GeoDataFrame:
    return gpd.GeoDataFrame(
        {"x": [xy[0] for xy in coords.values()], "y": [xy[1] for xy in coords.values()]},
        geometry=[Point(xy) for xy in coords.values()],
        index=pd.Index(coords.keys(), name="node"),
        crs=CRS,
    )


def _edge_geom(coords: dict[int, tuple[float, float]], u: int, v: int) -> LineString:
    return LineString([coords[u], coords[v]])


def _edges(
    coords: dict[int, tuple[float, float]],
    rows: list[dict],
    *,
    crs: str = CRS,
) -> gpd.GeoDataFrame:
    edge_rows = []
    for row in rows:
        item = dict(row)
        item.setdefault("geometry", _edge_geom(coords, int(item["u"]), int(item["v"])))
        item.setdefault("length_meter", float(item["geometry"].length))
        item.setdefault("time_min", float(item["length_meter"]))
        edge_rows.append(item)
    return gpd.GeoDataFrame(edge_rows, geometry="geometry", crs=crs)


def undirected_line_graph() -> UrbanGraph:
    coords = {0: (0.0, 0.0), 1: (10.0, 0.0), 2: (20.0, 0.0), 3: (30.0, 0.0)}
    edges = _edges(
        coords,
        [
            {"u": 0, "v": 1, "length_meter": 10.0, "time_min": 1.0},
            {"u": 1, "v": 2, "length_meter": 10.0, "time_min": 2.0},
            {"u": 2, "v": 3, "length_meter": 10.0, "time_min": 4.0},
        ],
    )
    return UrbanGraph(_nodes(coords), edges, is_multigraph=False, is_directed=False, crs=CRS, graph_type="walk")


def directed_oneway_graph() -> UrbanGraph:
    coords = {0: (0.0, 0.0), 1: (10.0, 0.0), 2: (20.0, 0.0), 3: (30.0, 0.0)}
    edges = _edges(
        coords,
        [
            {"u": 0, "v": 1, "length_meter": 10.0, "time_min": 1.0, "oneway": True},
            {"u": 1, "v": 2, "length_meter": 10.0, "time_min": 2.0, "oneway": False},
            {"u": 2, "v": 3, "length_meter": 10.0, "time_min": 4.0, "oneway": True},
        ],
    )
    return UrbanGraph(
        _nodes(coords),
        edges,
        is_multigraph=False,
        is_directed=True,
        edge_direction_column="oneway",
        crs=CRS,
        graph_type="walk",
    )


def multigraph_with_parallel_edges() -> UrbanGraph:
    coords = {0: (0.0, 0.0), 1: (10.0, 0.0), 2: (20.0, 0.0)}
    edges = _edges(
        coords,
        [
            {"u": 0, "v": 1, "k": 0, "length_meter": 10.0, "time_min": 5.0},
            {"u": 0, "v": 1, "k": 1, "length_meter": 10.0, "time_min": 1.0},
            {"u": 1, "v": 2, "k": 0, "length_meter": 10.0, "time_min": 2.0},
        ],
    )
    return UrbanGraph(_nodes(coords), edges, is_multigraph=True, is_directed=False, crs=CRS, graph_type="walk")


def disconnected_graph() -> UrbanGraph:
    coords = {
        0: (0.0, 0.0),
        1: (10.0, 0.0),
        2: (20.0, 0.0),
        10: (100.0, 0.0),
        11: (110.0, 0.0),
    }
    edges = _edges(
        coords,
        [
            {"u": 0, "v": 1, "length_meter": 10.0, "time_min": 1.0},
            {"u": 1, "v": 2, "length_meter": 10.0, "time_min": 1.0},
            {"u": 10, "v": 11, "length_meter": 10.0, "time_min": 1.0},
        ],
    )
    return UrbanGraph(_nodes(coords), edges, is_multigraph=False, is_directed=False, crs=CRS, graph_type="walk")


def tiny_walk_graph() -> UrbanGraph:
    coords = {100: (0.0, 0.0), 101: (20.0, 0.0)}
    edges = _edges(
        coords,
        [{"u": 100, "v": 101, "k": 0, "length_meter": 20.0, "time_min": 4.0, "oneway": False, "type": "walk"}],
    )
    return UrbanGraph(
        _nodes(coords),
        edges,
        is_multigraph=True,
        is_directed=False,
        edge_direction_column=None,
        crs=CRS,
        graph_type="walk",
    )


def tiny_public_transport_graph_with_sequence_attrs() -> UrbanGraph:
    coords = {200: (8.0, 2.0), 201: (40.0, 0.0)}
    nodes = _nodes(coords)
    nodes["type"] = ["platform", "stop"]
    nodes["route_refs"] = [["A", "B"], ["C"]]
    nodes["route_names"] = [["Alpha"], ["Gamma", "Delta"]]
    edges = _edges(
        coords,
        [
            {
                "u": 200,
                "v": 201,
                "k": 0,
                "length_meter": 32.0,
                "time_min": 3.0,
                "type": "subway",
            }
        ],
    )
    return UrbanGraph(nodes, edges, is_multigraph=True, is_directed=True, crs=CRS, graph_type="public_transport")
