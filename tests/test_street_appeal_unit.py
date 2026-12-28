"""Courtyards found from buildings and the felt cost of streets."""

import geopandas as gpd
import pandas as pd
import pytest
from shapely import LineString, Point, box

import iduedu
from iduedu import UrbanGraph


@pytest.fixture(name="block")
def block_fixture():
    """A street along y=0 with its pavement, a closed block of houses behind it and a park path far away."""
    lines = {
        "street": (LineString([(0, 0), (100, 0)]), "residential"),
        "pavement": (LineString([(0, 8), (100, 8)]), "footway"),
        "yard": (LineString([(30, 45), (70, 45)]), "footway"),
        "steps": (LineString([(30, 45), (30, 55)]), "steps"),
        "park": (LineString([(0, 400), (100, 400)]), "footway"),
    }
    points = [p for line, _ in lines.values() for p in line.coords]
    edges = gpd.GeoDataFrame(
        {
            "u": range(0, len(points), 2),
            "v": range(1, len(points), 2),
            "highway": [h for _, h in lines.values()],
            "length_meter": [line.length for line, _ in lines.values()],
            "time_min": 1.0,
        },
        geometry=[line for line, _ in lines.values()],
        index=list(lines),
        crs=32636,
    )
    nodes = gpd.GeoDataFrame(geometry=[Point(p) for p in points], crs=32636)
    houses = gpd.GeoDataFrame(geometry=[box(0, 15, 100, 30), box(0, 30, 15, 80), box(85, 30, 100, 80)], crs=32636)
    return UrbanGraph(nodes, edges, is_directed=False, is_multigraph=False), houses


def test_courtyards_are_behind_the_houses(block):
    graph, houses = block
    expected = {"street": False, "pavement": False, "yard": True, "steps": True, "park": False}
    assert iduedu.find_courtyards(graph, houses.to_crs(4326)).to_dict() == expected
    # The same street given apart, with another line of the table that is not a street.
    only_paths = graph.copy()
    only_paths.edges_gdf = graph.edges_gdf.drop("street")
    streets = graph.edges_gdf.loc[["street", "yard"]].to_crs(4326)
    found = iduedu.find_courtyards(only_paths, houses, streets=streets)
    assert found.to_dict() == {k: v for k, v in expected.items() if k != "street"}
    # A street without cars is a street of the walk graph, also when others are given.
    calm = graph.copy()
    calm.edges_gdf.loc["yard", "highway"] = "pedestrian"
    assert not iduedu.find_courtyards(calm, houses, streets=streets)["yard"]
    # Without houses nothing is a courtyard; without a front house the yard sees the street.
    assert not iduedu.find_courtyards(graph, houses.iloc[:0]).any()
    assert not iduedu.find_courtyards(graph, houses.iloc[1:]).any()


def test_felt_cost_multiplies_factors_and_keeps_the_graph(block):
    graph, houses = block
    courtyards = iduedu.find_courtyards(graph, houses)
    felt = iduedu.add_felt_cost(graph, {"steps": 2, "residential": 0.5}, courtyards=courtyards, courtyard_factor=3)
    assert felt.edges_gdf["felt_cost"].to_dict() == {
        "street": 50,
        "pavement": 100,
        "yard": 120,
        "steps": 60,
        "park": 100,
    }
    assert "felt_cost" not in graph.edges_gdf
    pd.testing.assert_series_equal(felt.edges_gdf["length_meter"], graph.edges_gdf["length_meter"])
    assert iduedu.shortest_path(felt, 4, 5, weight="felt_cost")[0] == 120
    timed = iduedu.add_felt_cost(graph, courtyards=courtyards, weight="time_min", column="felt_min")
    assert timed.edges_gdf["felt_min"].tolist() == [1, 1, 1.5, 1.5, 1]


def test_wrong_values_are_refused(block):
    graph, houses = block
    with pytest.raises(ValueError, match="steps"):
        iduedu.add_felt_cost(graph, {"steps": 0})
    with pytest.raises(ValueError, match="every edge"):
        iduedu.add_felt_cost(graph, courtyards=pd.Series([True], index=["yard"]))
    with pytest.raises(ValueError, match="positive"):
        iduedu.find_courtyards(graph, houses, street_distance=0)
    graph.edges_gdf = graph.edges_gdf.drop(columns="highway")
    with pytest.raises(ValueError, match="highway"):
        iduedu.add_felt_cost(graph, {"steps": 2})
