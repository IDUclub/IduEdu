import geopandas as gpd
import numpy as np
import pytest
from shapely.geometry import LineString, Point, box

from iduedu import (
    UrbanGraph,
    close_network_gaps,
    find_network_gaps,
    load_example,
    number_connected_components,
    single_source_dijkstra,
)

CRS = 32636


def street_graph(lines, *, directed=False, **columns):
    """Graph of straight lines: every distinct end is a node, numbered from 10 in the order of appearance."""
    ends = {}
    rows = []
    for line in lines:
        u, v = (ends.setdefault(tuple(line[i]), 10 + len(ends)) for i in (0, -1))
        rows.append((u, v, LineString(line)))
    edges = gpd.GeoDataFrame(
        {"u": [r[0] for r in rows], "v": [r[1] for r in rows], "type": "walk", **columns},
        geometry=[r[2] for r in rows],
        crs=CRS,
        index=[f"e{i}" for i in range(len(rows))],
    )
    edges["length_meter"] = edges.length
    edges["time_min"] = edges.length / 83.0
    nodes = gpd.GeoDataFrame(geometry=[Point(xy) for xy in ends], crs=CRS, index=list(ends.values()))
    return UrbanGraph(nodes_gdf=nodes, edges_gdf=edges, is_directed=directed, is_multigraph=False, crs=CRS)


# a street, a path parallel to it joined 200 m away, and the end of that path 6 m before the street
HOOK = [[(0, 0), (200, 0)], [(200, 0), (400, 0)], [(400, 0), (400, 50)], [(400, 50), (100, 50)], [(100, 50), (100, 6)]]


def test_dead_end_near_a_street_is_found_and_closed():
    graph = street_graph(HOOK)
    gaps = find_network_gaps(graph)

    assert len(gaps) == 1
    row = gaps.iloc[0]
    assert graph.nodes_gdf.geometry[row["node"]].equals(Point(100, 6))
    assert row["edge"] == "e0"
    assert row["gap_meter"] == pytest.approx(6)
    assert row["network_meter"] == pytest.approx(100 + 200 + 50 + 300 + 44)
    assert row.geometry.equals(LineString([(100, 6), (100, 0)]))
    assert gaps.crs == graph.crs

    closed = close_network_gaps(graph, gaps)
    assert len(graph.edges_gdf) == 5 and len(closed.edges_gdf) == 7  # the street is split and the link added
    link = closed.edges_gdf[np.isclose(closed.edges_gdf["length_meter"], 6)].iloc[0]
    assert link["type"] == "walk"
    assert link["time_min"] == pytest.approx(6 / (5000 / 60))
    start = graph.nodes_gdf.index[graph.nodes_gdf.geometry.geom_equals(Point(0, 0))][0]
    cost = single_source_dijkstra(closed, start, weight="length_meter", output="distances")
    assert cost.loc[row["node"]] == pytest.approx(106)
    assert find_network_gaps(closed).empty


def test_short_detours_and_far_streets_are_not_gaps():
    graph = street_graph(HOOK)
    assert find_network_gaps(graph, 5).empty
    assert find_network_gaps(graph, min_ratio=200).empty
    assert find_network_gaps(graph, min_saving=1000).empty
    # a short spur whose end is close to its own street
    assert find_network_gaps(street_graph([[(0, 0), (50, 0)], [(50, 0), (100, 0)], [(50, 0), (55, 12)]])).empty


def test_barrier_blocks_the_line_but_may_touch_its_end():
    graph = street_graph(HOOK)
    wall = gpd.GeoSeries([LineString([(90, 3), (110, 3)])], crs=CRS)
    assert find_network_gaps(graph, barriers=wall).empty
    assert find_network_gaps(graph, barriers=wall.to_crs(4326).iloc[0]).empty  # bare geometry: longitude, latitude
    building = gpd.GeoDataFrame(geometry=[box(90, 6, 110, 20)], crs=CRS)  # the path ends at its door
    assert len(find_network_gaps(graph, barriers=building)) == 1


def test_next_edge_is_tried_behind_a_barrier():
    graph = street_graph([*HOOK, [(0, 0), (0, 14)], [(0, 14), (95, 14)]])
    wall = gpd.GeoSeries([LineString([(90, 3), (110, 3)])], crs=CRS)
    gaps = find_network_gaps(graph, barriers=wall)
    assert "e4" in set(gaps["edge"])
    assert gaps["gap_meter"].min() == pytest.approx(5)


@pytest.mark.parametrize("tag", ["bridge", "tunnel"])
def test_bridge_and_tunnel_are_not_joined(tag):
    tags = ["yes", None, None, None, None]
    assert find_network_gaps(street_graph(HOOK, **{tag: tags})).empty
    assert len(find_network_gaps(street_graph(HOOK, **{tag: ["no", None, None, None, None]}))) == 1


def test_facing_dead_ends_and_separate_parts():
    # two separate streets whose ends face each other: one gap, not two
    graph = street_graph([[(0, 0), (100, 0)], [(108, 0), (200, 0)], [(200, 0), (300, 0)]])
    gaps = find_network_gaps(graph)
    assert len(gaps) == 1
    assert np.isinf(gaps["network_meter"].iloc[0])
    closed = close_network_gaps(graph, gaps)
    assert number_connected_components(closed) == 1
    assert len(closed.nodes_gdf) == len(graph.nodes_gdf)

    # a separate ring without dead ends is found too
    ring = [[(300, 10), (350, 10)], [(350, 10), (350, 60)], [(350, 60), (300, 60)], [(300, 60), (300, 10)]]
    line = [[(x, 0), (x + 100, 0)] for x in range(0, 600, 100)]
    gaps = find_network_gaps(street_graph([*line, *ring]))
    assert gaps["gap_meter"].tolist() == pytest.approx([10, 10])


def test_every_node_is_a_start_on_request():
    sides = [[(0, 0), (100, 0)], [(100, 0), (300, 0)], [(300, 0), (300, 15)], [(300, 15), (100, 15)]]
    sides += [[(100, 15), (0, 15)], [(300, 0), (400, 0)], [(0, 0), (0, -50)], [(0, 15), (0, 80)]]
    graph = street_graph(sides)
    assert find_network_gaps(graph).empty
    gaps = find_network_gaps(graph, dead_ends_only=False)
    assert gaps["gap_meter"].tolist() == pytest.approx([15, 15])


def test_one_way_streets_and_edge_types():
    graph = street_graph(HOOK[::-1], directed=True)
    gaps = find_network_gaps(graph)
    assert gaps["network_meter"].tolist() == pytest.approx([694])
    closed = close_network_gaps(graph, gaps)
    links = closed.edges_gdf[np.isclose(closed.edges_gdf["length_meter"], 6)]
    assert len(links) == 2  # both ways

    mixed = street_graph(HOOK)
    mixed.edges_gdf.loc["e0", "type"] = "bus"
    assert find_network_gaps(mixed, edge_types=["walk"]).empty
    assert len(find_network_gaps(mixed)) == 1
    assert find_network_gaps(mixed, edge_types=["tram"]).empty
    with pytest.raises(KeyError, match="type"):
        plain = street_graph(HOOK)
        plain.edges_gdf = plain.edges_gdf.drop(columns="type")
        find_network_gaps(plain, edge_types=["walk"])


def test_methods_match_functions():
    graph = street_graph(HOOK)
    gaps = graph.find_gaps()
    assert gaps.equals(find_network_gaps(graph))
    assert len(graph.close_gaps(gaps).edges_gdf) == len(close_network_gaps(graph, gaps).edges_gdf)


def test_invalid_input():
    graph = street_graph(HOOK)
    for wrong in ({"max_gap": 0}, {"max_gap": np.inf}, {"min_ratio": 0.5}, {"min_saving": -1}):
        with pytest.raises(ValueError, match=next(iter(wrong))):
            find_network_gaps(graph, **wrong)
    gaps = find_network_gaps(graph)
    with pytest.raises(TypeError, match="GeoDataFrame"):
        close_network_gaps(graph, "gaps")
    with pytest.raises(ValueError, match="absent"):
        close_network_gaps(graph, gaps.assign(edge="other"))
    same = close_network_gaps(graph, gaps.iloc[:0])
    assert same is not graph and len(same.edges_gdf) == len(graph.edges_gdf)


def test_real_district():
    graph = load_example("walk")
    gaps = find_network_gaps(graph)
    assert len(gaps) > 100
    assert gaps["gap_meter"].is_monotonic_increasing and gaps["gap_meter"].max() <= 20
    assert gaps["node"].is_unique
    assert ((gaps["network_meter"] >= 3 * gaps["gap_meter"]) & (gaps["network_meter"] > 60)).all()
    np.testing.assert_allclose(gaps.length, gaps["gap_meter"], atol=1e-6)
    some = gaps.iloc[:50]
    closed = close_network_gaps(graph, some)
    closed.validate()
    assert len(find_network_gaps(closed)) < len(gaps) - 40
