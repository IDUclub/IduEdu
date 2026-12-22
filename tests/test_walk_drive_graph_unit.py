import geopandas as gpd
import numpy as np
import pandas as pd
import pytest
from shapely.geometry import LineString, Point, Polygon

from iduedu import (
    UrbanGraph,
    apply_urban_graph_changes,
    get_street_graph,
    get_walk_drive_graph,
    join_pt_walk_graph,
    join_walk_drive_graph,
    mode_graph,
    nearest_edges,
    nearest_nodes,
    project_objects2urban_graph,
    read_urban_graph,
    write_urban_graph,
)
from iduedu.graph_builders import drive_walk_builders

pytestmark = pytest.mark.unit

TERRITORY = Polygon([(30.29, 59.89), (30.36, 59.89), (30.36, 59.93), (30.29, 59.93)])
# A road A-B-C, a footway B-D-E across a park, a road E-F that only the footway joins to the first one.
A, B, C = (30.300, 59.900), (30.320, 59.900), (30.340, 59.900)
D, E, F = (30.320, 59.903), (30.320, 59.906), (30.340, 59.906)


def _way(way_id, points, **tags):
    return {"type": "way", "id": way_id, "tags": tags, "geometry": [{"lon": x, "lat": y} for x, y in points]}


WAYS = [
    _way(1, [A, B, C], highway="residential", name="Main"),
    _way(2, [B, D, E], highway="footway"),
    _way(3, [E, F], highway="residential", oneway="yes"),
]


@pytest.fixture(autouse=True)
def osm(monkeypatch):
    monkeypatch.setattr(drive_walk_builders, "get_network_by_filters", lambda polygon, way_filter: pd.DataFrame(WAYS))


@pytest.fixture
def graph():
    return get_walk_drive_graph(territory=TERRITORY, keep_largest_subgraph=False)


def _points(*places):
    return gpd.GeoDataFrame(geometry=[Point(p) for p in places], crs=4326)


def _node(graph, place, layer="walk"):
    nodes = graph.nodes_gdf[graph.nodes_gdf["type"].eq("drive") == (layer == "drive")]
    point = _points(place).to_crs(graph.crs).geometry.item()
    distance = nodes.distance(point)
    assert distance.min() < 0.05
    return distance.idxmin()


def _edge_types(graph, path):
    kinds = graph.edges_gdf.groupby(["u", "v"])["type"].first()
    return [kinds[(u, v)] if (u, v) in kinds.index else kinds[(v, u)] for u, v in zip(path[:-1], path[1:])]


def _path(graph, source, target):
    return graph.shortest_path(source, target, weight="time_min")


def test_layers_and_links(graph):
    assert graph.type == "walk_drive" and graph.is_directed and graph.edge_direction_column == "oneway"
    assert not graph.edges_gdf.duplicated(["u", "v", "k"]).any()
    assert graph.edges_gdf["time_min"].notna().all() and graph.edges_gdf["oneway"].dtype == bool
    counts = graph.edges_gdf["type"].value_counts()
    assert set(counts.index) == {"walk", "drive", "car_access", "parking"}
    # A, B, C, E and F have a road; D lies on the footway, inside an edge.
    assert counts["car_access"] == counts["parking"] == 5
    assert (graph.nodes_gdf["type"] == "drive").sum() == 5
    links = graph.edges_gdf[graph.edges_gdf["type"].isin(["car_access", "parking"])]
    places = graph.nodes_gdf.geometry
    assert (links["length_meter"] == 0).all()
    assert np.allclose(places[links["u"]].distance(places[links["v"]], align=False), 0)


def test_times_are_those_of_the_mode_graphs_plus_the_changes(graph):
    street = get_street_graph(territory=TERRITORY, modes=["walk", "drive"])
    drive = mode_graph(street, "drive")
    drive_time = drive.edges_gdf.loc[drive.edges_gdf["name"].eq("Main"), "time_min"].sum()
    cost, path = _path(graph, _node(graph, A), _node(graph, C))
    assert cost == pytest.approx(drive_time + 1.0 + 2.0, abs=0.01)
    assert _edge_types(graph, path) == ["car_access", "drive", "drive", "parking"]


def test_a_car_does_not_follow_a_footway(graph):
    # Only the footway leads from one road to the other: driving on means leaving the car and taking one again.
    cost, path = _path(graph, _node(graph, A, "drive"), _node(graph, F, "drive"))
    kinds = _edge_types(graph, path)
    assert [kind for kind in kinds if kind != "drive"] == ["parking", "walk", "car_access"]
    kind_times = graph.edges_gdf.groupby("type")["time_min"].min()
    assert cost > kind_times["walk"] + 3.0


def test_one_way_roads_hold_for_the_car_and_not_on_foot(graph):
    forward = _path(graph, _node(graph, E, "drive"), _node(graph, F, "drive"))
    assert _edge_types(graph, forward[1]) == ["drive"]
    back = _path(graph, _node(graph, F), _node(graph, E))
    assert _edge_types(graph, back[1]) == ["walk"]


def test_link_times_are_parameters():
    free = get_walk_drive_graph(
        territory=TERRITORY, access_time_min=0, parking_time_min=7.5, keep_largest_subgraph=False
    )
    times = free.edges_gdf.groupby("type")["time_min"].agg(["min", "max"])
    assert times.loc["car_access"].tolist() == [0, 0] and times.loc["parking"].tolist() == [7.5, 7.5]
    for value in (-1, np.nan, np.inf):
        with pytest.raises(ValueError, match="parking_time_min"):
            get_walk_drive_graph(territory=TERRITORY, parking_time_min=value)


def test_largest_component_drops_a_road_that_no_walk_reaches(monkeypatch):
    motorway = _way(4, [(30.300, 59.920), (30.340, 59.920)], highway="motorway")
    rows = pd.DataFrame([*WAYS, motorway])
    monkeypatch.setattr(drive_walk_builders, "get_network_by_filters", lambda polygon, way_filter: rows)
    whole = get_walk_drive_graph(territory=TERRITORY, keep_largest_subgraph=False)
    assert len(whole.nodes_gdf) == 12
    assert len(get_walk_drive_graph(territory=TERRITORY).nodes_gdf) == 10  # both roads stay, one of them one-way


def test_objects_are_matched_to_the_walking_layer(graph):
    objects = _points(A, B, C, E, F, (30.330, 59.9001))
    in_car = set(graph.nodes_gdf.index[graph.nodes_gdf["type"].eq("drive")])
    assert in_car.isdisjoint(nearest_nodes(graph, objects))
    assert in_car.isdisjoint(nearest_edges(graph, objects)[["u", "v"]].to_numpy().ravel())
    changes, mapping = project_objects2urban_graph(graph, objects, 5000 / 60)
    assert in_car.isdisjoint(mapping)
    changed = apply_urban_graph_changes(graph, changes)
    deleted = graph.edges_gdf.merge(changes.edges_to_delete[["u", "v", "k"]], on=["u", "v", "k"])
    assert deleted["type"].tolist() == ["walk"]
    assert np.isfinite(_path(changed, mapping.iloc[-1], _node(changed, F))[0])


def test_a_drive_graph_alone_still_matches_objects(graph):
    drive_nodes = graph.nodes_gdf.index[graph.nodes_gdf["type"].eq("drive")]
    assert set(nearest_nodes(graph.subgraph_by_nodes(drive_nodes), _points(A, F))) <= set(drive_nodes)


def test_public_transport_joins_the_walking_layer(graph):
    stops = _points((30.310, 59.9001), (30.330, 59.9059)).to_crs(graph.crs)
    nodes = pd.concat([stops.assign(type="platform"), stops.assign(type="bus")], ignore_index=True)
    geometry = nodes.geometry
    pairs = [(0, 2, "boarding", 3.0), (2, 0, "alighting", 0.0), (1, 3, "boarding", 3.0), (3, 1, "alighting", 0.0)]
    pairs += [(2, 3, "bus", 2.0), (3, 2, "bus", 2.0)]
    edges = gpd.GeoDataFrame(
        [{"u": u, "v": v, "k": 0, "type": kind, "time_min": t, "length_meter": 1.0} for u, v, kind, t in pairs],
        geometry=[LineString([geometry[u], geometry[v]]) for u, v, _, _ in pairs],
        crs=graph.crs,
    )
    transport = UrbanGraph(nodes_gdf=nodes, edges_gdf=edges, is_multigraph=True, is_directed=True, crs=graph.crs)
    joined = join_pt_walk_graph(transport, graph)
    platforms = joined.nodes_gdf.index[joined.nodes_gdf["type"].eq("platform")]
    assert len(platforms) == 2
    touching = joined.edges_gdf[joined.edges_gdf["u"].isin(platforms) | joined.edges_gdf["v"].isin(platforms)]
    assert set(touching["type"]) == {"walk", "boarding", "alighting"}
    assert {"drive", "parking", "car_access", "bus"} <= set(joined.edges_gdf["type"])


def test_graph_operations_keep_the_layers(graph, tmp_path):
    path = tmp_path / "walk_drive.urbangraph"
    write_urban_graph(graph, path)
    again = read_urban_graph(path)
    assert again.type == "walk_drive" and len(again.edges_gdf) == len(graph.edges_gdf)
    clipped = graph.clip(gpd.GeoSeries([TERRITORY], crs=4326))
    assert clipped.edges_gdf["type"].value_counts().to_dict() == graph.edges_gdf["type"].value_counts().to_dict()


def test_join_checks_its_graphs():
    street = get_street_graph(territory=TERRITORY, modes=["walk", "drive"])
    walk, drive = mode_graph(street, "walk", simplify=False), mode_graph(street, "drive", simplify=False)
    with pytest.raises(ValueError, match="undirected"):
        join_walk_drive_graph(drive, drive)
    with pytest.raises(ValueError, match="oneway"):
        join_walk_drive_graph(walk, walk)
    joined = join_walk_drive_graph(walk, drive)
    assert set(walk.nodes_gdf.index) <= set(joined.nodes_gdf.index)
    assert "type" not in walk.nodes_gdf.columns and "type" not in drive.nodes_gdf.columns  # inputs stay as they were


def test_a_territory_without_streets_gives_an_empty_graph(monkeypatch):
    monkeypatch.setattr(drive_walk_builders, "get_network_by_filters", lambda polygon, way_filter: pd.DataFrame())
    empty = get_walk_drive_graph(territory=TERRITORY)
    assert empty.edges_gdf.empty and empty.type == "walk_drive" and empty.is_directed
