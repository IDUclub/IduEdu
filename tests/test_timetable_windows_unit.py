"""Statistics across timetable departure and arrival windows."""

from datetime import time

import numpy as np
import pandas as pd
import pytest
from scipy import sparse

from iduedu import (
    aggregate_objects,
    centrality,
    dijkstra_parallel,
    diversity,
    multi_source_dijkstra,
    nearest_objects,
    od_matrix,
    single_source_dijkstra,
)
from iduedu.graph import routing
from tests.factories import _edges
from tests.test_timetable_routing_unit import COORDS, timetable_graph

pytestmark = pytest.mark.unit
WINDOW = ("08:02", time(8, 12), 2)
TIMES = range(482, 492, 2)
STATS = [
    (None, np.mean),
    ("mean", np.mean),
    ("median", np.median),
    ("min", np.min),
    ("max", np.max),
    (37, lambda values, axis: np.percentile(values, 37, axis=axis)),
]


@pytest.mark.parametrize("stat,reduce", STATS)
@pytest.mark.parametrize(
    "search,args,options",
    [
        (single_source_dijkstra, (0,), {"target_nodes": [4, 5], "output": "distances"}),
        (multi_source_dijkstra, (), {"source_nodes": [0, 3], "target_nodes": [4, 5], "output": "distances"}),
        (dijkstra_parallel, (), {"source_nodes": [0, 3, 0], "target_nodes": [5, 4, 5], "output": "distances"}),
        (od_matrix, (), {"origins_nodes": [0, 3, 0], "destination_nodes": [4, 5, 4], "mode": "pairwise"}),
        (od_matrix, (), {"origins_nodes": [0, 3, 0], "destination_nodes": [5, 4, 5]}),
    ],
)
def test_departure_window_reduces_single_time_distances(stat, reduce, search, args, options):
    graph = timetable_graph()
    samples = [search(graph, *args, departure_time=clock, **options) for clock in TIMES]
    actual = search(graph, *args, departure_time=WINDOW, stat=stat, **options)
    first = samples[0]
    assert type(actual) is type(first)
    pd.testing.assert_index_equal(actual.index, first.index)
    if isinstance(actual, pd.DataFrame):
        pd.testing.assert_index_equal(actual.columns, first.columns)
        pd.testing.assert_series_equal(actual.dtypes, first.dtypes)
    else:
        assert actual.dtype == first.dtype
    assert actual.attrs.keys() == first.attrs.keys()
    for key in first.attrs:
        pd.testing.assert_series_equal(actual.attrs[key], first.attrs[key])
    np.testing.assert_allclose(actual.to_numpy(), reduce([sample.to_numpy() for sample in samples], axis=0))


@pytest.mark.parametrize("stat,reduce", STATS)
def test_arrival_window_reduces_reverse_searches(stat, reduce):
    graph = timetable_graph()
    opts = {"reverse": True, "output": "distances", "target_nodes": [0, 1, 3], "max_transfers": 1}
    samples = [single_source_dijkstra(graph, 5, arrival_time=clock, **opts).to_numpy() for clock in range(502, 507)]
    actual = graph.single_source_dijkstra(5, arrival_time=(502, 507), stat=stat, **opts)
    np.testing.assert_allclose(actual.to_numpy(), reduce(samples, axis=0))


def test_unreachable_samples_and_implicit_labels():
    graph = timetable_graph()
    # From A, departures at 08:20, 08:21 and 08:22 catch the last trip; the 08:23 departure misses it.
    opts = {"output": "distances", "departure_time": (500, 504)}
    mean = graph.single_source_dijkstra(1, **opts)
    median = graph.single_source_dijkstra(1, stat="median", **opts)
    assert mean.loc[4] == np.inf
    assert median.loc[4] == 13.5
    assert graph.single_source_dijkstra(1, stat=100, **opts).loc[4] == np.inf
    assert graph.single_source_dijkstra(1, stat=75, **opts).loc[4] == np.inf
    assert graph.single_source_dijkstra(1, stat=0, **opts).loc[4] == 12
    assert 0 not in mean.index
    never_reached = graph.single_source_dijkstra(1, target_nodes=[0], stat=37, **opts)
    assert never_reached.loc[0] == np.inf
    dense = graph.single_source_dijkstra(1, distance_format="dense", **opts)
    assert dense[graph.nodes_gdf.index.get_loc(0)] == np.inf
    assert not np.isnan(dense).any()

    parallel = graph.dijkstra_parallel(source_nodes=[1, 1], **opts)
    assert parallel.index.tolist() == [1, 1]
    assert parallel[4].tolist() == [np.inf, np.inf]
    assert 0 not in parallel.columns
    explicit = graph.dijkstra_parallel(source_nodes=[1], target_nodes=iter([4, 0, 4]), stat="min", **opts)
    assert explicit.columns.tolist() == [4, 0, 4]
    np.testing.assert_array_equal(explicit.to_numpy(), [[12.0, np.inf, 12.0]])


def test_window_nearest_source_uses_most_frequent_reachable_owner():
    graph = timetable_graph()
    # The trip from A beats the 15-minute walk from E at 08:20–08:22, then only the walk remains.
    walk = _edges(COORDS, [{"u": 5, "v": 4, "type": "walk", "time_min": 15.0}])
    graph.edges_gdf = pd.concat([graph.edges_gdf, walk], ignore_index=True)
    options = {"source_nodes": [5, 1], "departure_time": (500, 504)}
    actual = graph.multi_source_dijkstra_nearest_source(stat="median", **options)
    expected = graph.multi_source_dijkstra(output="distances", stat="median", **options)
    pd.testing.assert_series_equal(actual["dist"], expected)
    assert actual.loc[4, "source_node"] == 1
    assert 0 not in actual.index
    tied = graph.multi_source_dijkstra_nearest_source(source_nodes=[5, 1], departure_time=(502, 504))
    assert tied.loc[4, "source_node"] == 1


def test_fractional_window_excludes_the_end():
    graph = timetable_graph()
    opts = {"target_nodes": [4], "output": "distances"}
    actual = graph.single_source_dijkstra(0, departure_time=("08:02", "08:03", 0.25), stat="min", **opts)
    expected = graph.single_source_dijkstra(0, departure_time="08:02:45", **opts)
    pd.testing.assert_series_equal(actual, expected)


@pytest.mark.parametrize("mode", ["pairwise", "all_to_all"])
def test_iter_od_matrix_arranges_each_window_in_origin_batches(mode):
    graph = timetable_graph()
    opts = {"origins_nodes": [0, 3, 0], "destination_nodes": [4, 5, 4], "mode": mode, "distance_format": "dense"}
    samples = [graph.od_matrix(departure_time=clock, **opts) for clock in TIMES]
    blocks = list(graph.iter_od_matrix(departure_time=WINDOW, batch_size=2, stat="max", **opts))
    assert [len(block) for block in blocks] == [2, 1]
    np.testing.assert_allclose(np.concatenate(blocks), np.max(samples, axis=0))


def test_iter_od_matrix_with_an_arrival_window():
    graph = timetable_graph()
    opts = {"origins_nodes": [0, 3], "destination_nodes": [4, 5]}
    samples = [graph.od_matrix(arrival_time=clock, **opts).to_numpy() for clock in range(502, 507)]
    blocks = list(graph.iter_od_matrix(arrival_time=(502, 507), stat="median", batch_size=1, **opts))
    np.testing.assert_allclose(np.concatenate([block.to_numpy() for block in blocks]), np.median(samples, axis=0))


def test_sparse_window_keeps_zero_distances_and_omits_infinity():
    graph = timetable_graph()
    opts = {"origins_nodes": [1, 3], "destination_nodes": [1, 4], "departure_time": (500, 504), "stat": "mean"}
    actual = graph.od_matrix(distance_format="sparse", **opts)
    assert isinstance(actual, sparse.csr_array)
    assert actual.nnz == 2
    assert actual[0, 0] == 0
    assert actual[1, 1] == pytest.approx(graph.od_matrix(distance_format="dense", **opts)[1, 1])
    blocks = graph.iter_od_matrix(distance_format="sparse", batch_size=1, **opts)
    for actual_block, expected_row in zip(blocks, actual.toarray()):
        assert isinstance(actual_block, sparse.csr_array)
        np.testing.assert_array_equal(actual_block.toarray()[0], expected_row)


@pytest.mark.parametrize("stat,reduce", STATS)
def test_window_accessibility_uses_per_time_counts_and_sums(stat, reduce):
    graph = timetable_graph()
    objects = pd.DataFrame({"graph_node_id": [2, 4, 5], "value": [2.0, 3.0, 7.0]})
    options = {"origins_nodes": [0, 3], "gdf_objects": objects, "columns": ["value"]}
    samples = [aggregate_objects(graph, 20, departure_time=clock, **options) for clock in TIMES]
    actual = graph.aggregate_objects(20, departure_time=WINDOW, stat=stat, **options)
    columns = ["count_20", "value_sum_20"]
    expected = reduce([sample[columns].to_numpy() for sample in samples], axis=0)
    np.testing.assert_allclose(actual[columns], expected)
    np.testing.assert_allclose(actual["value_mean_20"], expected[:, 1] / expected[:, 0])


@pytest.mark.parametrize("stat,reduce", STATS)
def test_window_centrality_uses_per_time_scores(stat, reduce):
    graph = timetable_graph()
    opts = {"measures": ["reach", "harmonic", "gravity"], "cutoffs": [15, 20], "weight": "time_min"}
    samples = [centrality(graph, departure_time=clock, **opts) for clock in TIMES]
    actual = graph.centrality(departure_time=WINDOW, stat=stat, **opts)
    np.testing.assert_allclose(actual.to_numpy(), reduce([sample.to_numpy() for sample in samples], axis=0))


@pytest.mark.parametrize("stat,reduce", STATS)
def test_window_diversity_uses_reduced_category_sums(stat, reduce):
    graph = timetable_graph()
    objects = pd.DataFrame({"graph_node_id": [2, 4, 5], "category": ["a", "b", "b"], "value": [2.0, 3.0, 7.0]})
    per_time = []
    for clock in TIMES:
        costs = od_matrix(graph, origins_nodes=[0], destination_nodes=[2, 4, 5], departure_time=clock).to_numpy()[0]
        reached = objects[costs <= 20].groupby("category")["value"].sum()
        per_time.append(reached.reindex(["a", "b"], fill_value=0).to_numpy())
    amounts = reduce(per_time, axis=0)
    present = amounts[amounts > 0]
    share = present / present.sum()
    entropy = -(share * np.log(share)).sum()
    actual = diversity(
        graph,
        20,
        gdf_objects=objects,
        category="category",
        values="value",
        origins_nodes=[0],
        departure_time=WINDOW,
        stat=stat,
        hill_order=1,
    )
    np.testing.assert_allclose(actual.to_numpy(), [[len(present), entropy, np.exp(entropy)]])
    pd.testing.assert_frame_equal(
        actual,
        graph.diversity(
            20,
            gdf_objects=objects,
            category="category",
            values="value",
            origins_nodes=[0],
            departure_time=WINDOW,
            stat=stat,
            hill_order=1,
        ),
    )


@pytest.mark.parametrize(
    "options,match",
    [
        ({"departure_time": ()}, "window must be"),
        ({"departure_time": (480,)}, "window must be"),
        ({"departure_time": (480, 490, 2, 3)}, "window must be"),
        ({"departure_time": (480, None)}, "window end"),
        ({"departure_time": (480, 490, 0)}, "positive"),
        ({"departure_time": (480, 490, -1)}, "positive"),
        ({"departure_time": (480, 490, np.inf)}, "positive"),
        ({"departure_time": (480, 480)}, "end must be after start"),
        ({"arrival_time": (490, 480)}, "end must be after start"),
        ({"departure_time": 480, "stat": "min"}, "stat needs"),
        ({"stat": 0}, "stat needs"),
        ({"departure_time": WINDOW, "stat": "average"}, "stat must be"),
        ({"departure_time": WINDOW, "stat": 101}, "stat must be"),
        ({"departure_time": WINDOW, "stat": np.nan}, "stat must be"),
        ({"departure_time": WINDOW, "stat": True}, "stat must be"),
        ({"departure_time": WINDOW, "arrival_time": 490}, "not both"),
    ],
)
def test_invalid_windows_and_statistics(options, match):
    with pytest.raises(ValueError, match=match):
        single_source_dijkstra(timetable_graph(), 0, output="distances", **options)


def test_unsupported_window_options():
    graph = timetable_graph()
    for output in ("paths", "both"):
        with pytest.raises(ValueError, match="output='distances'"):
            graph.single_source_dijkstra(0, departure_time=WINDOW, output=output)
    options = {"origins_nodes": [0], "object_nodes": [4]}
    with pytest.raises(ValueError, match="nearest_objects does not support time windows"):
        nearest_objects(graph, departure_time=WINDOW, **options)
    with pytest.raises(ValueError, match="nearest_objects does not support time windows"):
        graph.nearest_objects(arrival_time=WINDOW, **options)


def test_departure_window_reuses_the_compiled_timetable(monkeypatch):
    graph = timetable_graph()
    compile_timetable = routing.compile_timetable
    compiled = []

    def record_compile(*args, **kwargs):
        timetable = compile_timetable(*args, **kwargs)
        compiled.append(timetable)
        return timetable

    monkeypatch.setattr(routing, "compile_timetable", record_compile)
    graph.multi_source_dijkstra(source_nodes=[0], departure_time=WINDOW, stat="max", output="distances")
    graph.dijkstra_parallel(source_nodes=[0, 3], departure_time=WINDOW, stat="max", output="distances")
    assert len(compiled) == 1


@pytest.mark.parametrize("stat", ["mean", "median", "max", 37])
@pytest.mark.parametrize(
    "search,args,options",
    [
        (single_source_dijkstra, (0,), {"target_nodes": [4, 5], "output": "distances", "distance_format": "dense"}),
        (dijkstra_parallel, (), {"source_nodes": [0, 3], "target_nodes": [5, 4], "output": "distances"}),
        (od_matrix, (), {"origins_nodes": [0, 3], "destination_nodes": [4, 5]}),
    ],
)
def test_window_cutoff_applies_to_the_statistic(stat, search, args, options):
    graph = timetable_graph()
    uncut = np.asarray(search(graph, *args, departure_time=WINDOW, stat=stat, **options), dtype=float)
    samples = np.stack([np.asarray(search(graph, *args, departure_time=t, **options), dtype=float) for t in TIMES])
    finite = np.unique(samples[np.isfinite(samples)])
    assert len(finite) > 1
    for cutoff in (finite[:-1] + finite[1:]) / 2:
        actual = np.asarray(search(graph, *args, departure_time=WINDOW, stat=stat, cutoff=cutoff, **options))
        np.testing.assert_allclose(actual, np.where(uncut > cutoff, np.inf, uncut))


def test_window_mean_keeps_a_target_with_one_slow_departure():
    graph = timetable_graph()
    opts = {"target_nodes": [4, 5], "output": "distances", "distance_format": "dense"}
    samples = np.stack([single_source_dijkstra(graph, 0, departure_time=t, **opts) for t in TIMES])
    mean = samples.mean(axis=0)
    slow = np.isfinite(mean) & (samples.max(axis=0) > mean)
    assert slow.any()
    cutoff = float(np.min(samples.max(axis=0)[slow])) - 1e-6
    cutoff = max(cutoff, float(np.max(mean[slow])))
    actual = single_source_dijkstra(graph, 0, departure_time=WINDOW, cutoff=cutoff, **opts)
    assert np.isfinite(actual[slow & (mean <= cutoff)]).all()
