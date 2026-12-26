import inspect
import re
import warnings
from collections.abc import Iterator
from dataclasses import fields
from pathlib import Path

import geopandas as gpd
import pandas as pd
import pytest
from geopandas.testing import assert_geodataframe_equal
from shapely.geometry import Point, box

import iduedu
from tests.factories import undirected_line_graph

_ORIGIN_FUNCTIONS = (
    "aggregate_objects",
    "diversity",
    "nearest_objects",
    "od_matrix",
    "iter_od_matrix",
    "route_directness",
)
_GRAPH_FUNCTIONS = (
    "apply_urban_graph_changes",
    "clip_urban_graph",
    "project_objects2urban_graph",
    "relabel_urban_graph",
    "subgraph_by_nodes",
)


@pytest.fixture
def example_calls():
    graph = undirected_line_graph()
    objects = gpd.GeoDataFrame({"kind": ["shop"]}, geometry=[Point(15, 2)], index=[100], crs=graph.crs)
    endpoints = {"origin_nodes": [0], "destination_nodes": [2]}
    return graph, {
        "aggregate_objects": {"cutoff": 3, "origin_nodes": [0], "object_nodes": [2]},
        "diversity": {"cutoff": 3, "category": "kind", "origin_nodes": [0], "gdf_objects": objects},
        "nearest_objects": {"origin_nodes": [0], "object_nodes": [2]},
        "od_matrix": endpoints,
        "iter_od_matrix": endpoints,
        "route_directness": endpoints,
        "nearest_nodes": {"gdf_objects": objects},
        "nearest_edges": {"gdf_objects": objects},
        "project_objects": {"gdf_objects": objects, "speed_m_per_min": 60},
        "project_objects2urban_graph": {"gdf_objects": objects, "speed_m_per_min": 60},
        "apply_urban_graph_changes": {"changes": iduedu.UrbanGraphChanges()},
        "clip_urban_graph": {"polygon": gpd.GeoSeries([box(-1, -1, 21, 1)], crs=graph.crs)},
        "relabel_urban_graph": {"by": "coordinates"},
        "subgraph_by_nodes": {"nodes": [0, 1]},
    }


def _assert_same(actual, expected):
    assert type(actual) is type(expected)
    if isinstance(expected, gpd.GeoDataFrame):
        assert_geodataframe_equal(actual, expected)
    elif isinstance(expected, pd.DataFrame):
        pd.testing.assert_frame_equal(actual, expected)
    elif isinstance(expected, pd.Series):
        pd.testing.assert_series_equal(actual, expected)
    elif isinstance(expected, iduedu.UrbanGraph):
        assert_geodataframe_equal(actual.nodes_gdf, expected.nodes_gdf)
        assert_geodataframe_equal(actual.edges_gdf, expected.edges_gdf)
    elif isinstance(expected, iduedu.UrbanGraphChanges):
        for field in fields(expected):
            _assert_same(getattr(actual, field.name), getattr(expected, field.name))
    elif isinstance(expected, (Iterator, tuple)):
        for actual_item, expected_item in zip(actual, expected, strict=True):
            _assert_same(actual_item, expected_item)
    else:
        assert actual == expected


@pytest.mark.parametrize(
    ("owner", "name", "old", "new"),
    [
        *(
            (owner, name, "origins_nodes", "origin_nodes")
            for owner in ("function", "method")
            for name in _ORIGIN_FUNCTIONS
        ),
        *(("function", name, "graph_gdf", "graph") for name in _GRAPH_FUNCTIONS),
        ("function", "project_objects2urban_graph", "objects_gdf", "gdf_objects"),
        *(("function", name, "gdf", "gdf_objects") for name in ("nearest_nodes", "nearest_edges")),
        *(
            ("method", name, "objects_gdf", "gdf_objects")
            for name in ("project_objects", "nearest_nodes", "nearest_edges")
        ),
    ],
)
def test_renamed_parameter(example_calls, owner, name, old, new):
    graph, examples = example_calls
    kwargs = examples[name].copy()
    if owner == "method":
        function = getattr(graph, name)
    else:
        function = getattr(iduedu, name)
        kwargs["graph" if name in _GRAPH_FUNCTIONS else "urban_graph"] = graph

    signature = inspect.signature(function)
    assert new in signature.parameters
    assert old not in signature.parameters
    assert re.search(rf"\b{old}\b", function.__doc__ or "") is None

    old_kwargs = kwargs.copy()
    old_kwargs[old] = old_kwargs.pop(new)
    message = f"`{old}` of {name}() is renamed to `{new}`; the old name will be removed in IduEdu 4.0"
    with pytest.warns(FutureWarning, match=f"^{re.escape(message)}$") as caught:
        actual = function(**old_kwargs)
        if isinstance(actual, Iterator):
            actual = tuple(actual)
    assert len(caught) == 1
    assert Path(caught[0].filename) == Path(__file__)

    with warnings.catch_warnings():
        warnings.simplefilter("error", FutureWarning)
        expected = function(**kwargs)
        if isinstance(expected, Iterator):
            expected = tuple(expected)
    _assert_same(actual, expected)

    with pytest.raises(TypeError, match=rf"`{old}`.*`{new}`"):
        function(**kwargs, **{old: kwargs[new]})

    if signature.parameters[new].kind is inspect.Parameter.POSITIONAL_OR_KEYWORD:
        bound = signature.bind(**kwargs)
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message=re.escape(message), category=FutureWarning)
            with pytest.raises(TypeError, match=f"multiple values for argument '{new}'"):
                function(*bound.args, **bound.kwargs, **{old: kwargs[new]})
