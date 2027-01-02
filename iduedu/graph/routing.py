# pylint: disable=too-many-lines
"""Shared Dijkstra workflows for distances, routes and origin-destination tables."""

from functools import partial
from typing import Any, Iterable, Iterator, Literal

import numpy as np
import pandas as pd
from scipy import sparse

from iduedu import _rust
from iduedu._renamed import renamed_parameters
from iduedu.config import config
from iduedu.graph.graph_inputs import _positions, _targets, resolve_graph_nodes_input
from iduedu.graph.routing_result import (
    DistanceFormat,
    ShortestPathResult,
    _distance_csr,
    _distance_series,
    _distance_table,
    _finish,
    _groups,
    _lookup,
    _PathStore,
    _RouteList,
    _store,
    _validate_distance_format,
)
from iduedu.graph.timetable_routing import (
    WindowStat,
    clock_search,
    clock_window,
    compile_timetable,
    max_boardings,
    parse_clock,
    require_clock,
    transfer_minutes,
)
from iduedu.graph.turns import TurnGraph, check_turns
from iduedu.graph.urban_graph import UrbanGraph

Output = Literal["distances", "paths", "both"]
PathStorage = Literal["eager", "lazy"]
PairMethod = Literal["bidirectional", "astar", "alt", "dijkstra"]
RoutingTable = pd.Series | pd.DataFrame
RoutingOutput = RoutingTable | ShortestPathResult | np.ndarray | sparse.csr_array


def _validate_options(output, path_storage, max_workers=None, batch_size=None):
    if output not in {"distances", "paths", "both"}:
        raise ValueError("output must be 'distances', 'paths' or 'both'")
    if path_storage not in {"eager", "lazy"}:
        raise ValueError("path_storage must be 'eager' or 'lazy'")
    if path_storage == "lazy" and output != "both":
        raise ValueError("path_storage='lazy' requires output='both'")
    for name, value in (("max_workers", max_workers), ("batch_size", batch_size)):
        if value is not None:
            if isinstance(value, bool) or not isinstance(value, int):
                raise TypeError(f"{name} must be int | None, got {type(value).__name__}")
            if value < 1:
                raise ValueError(f"{name} must be >= 1, got {value}")


def _resolve_cutoff(cutoff, threshold=None):
    if cutoff is not None and threshold is not None:
        raise ValueError("Pass either cutoff or threshold, not both")
    value = threshold if threshold is not None else cutoff
    if value is not None and (np.isnan(value) or value < 0):
        raise ValueError("cutoff must be >= 0 and must not be NaN")
    return value


def _cutoff_float(cutoff):
    return np.float32(np.inf if cutoff is None else cutoff)


# UrbanGraph._csr_cache: [adjacency matrix, CsrGraph, transposed CsrGraph | None, node id array | None,
# (nodes index, edges table, weight) last validated for this matrix | None,
# (nodes table, its geometry array, x, y) of the node coordinates in matrix order | None,
# {landmark count: LandmarkTable} for ALT searches | None,
# copies of the edge columns the matrix was built from (see _matrix_source) | None,
# (timetable table, edges table, {backward: (compiled TimetableGraph, horizon)}) of timetable searches | None,
# contraction hierarchy | None, (turn cost and angle, edge geometries, TurnGraph) | None]
_MATRIX, _FORWARD, _REVERSE, _NODE_IDS, _CHECKED, _COORDS, _LANDMARKS, _SOURCE, _TIMETABLE, _HIERARCHY, _TURNS = range(
    11
)
PAIR_METHODS = ("bidirectional", "astar", "alt", "dijkstra")
#: Landmarks of method="alt": more make the estimate sharper and the tables larger (8 bytes per node
#: and landmark on a directed graph, 4 on an undirected one).
ALT_LANDMARKS = 16


def _cache(urban_graph):
    """Rust view of the cached adjacency matrix, rebuilt only when the matrix object changes."""
    matrix = urban_graph.adjacency_matrix
    cache = urban_graph._csr_cache  # pylint: disable=protected-access
    if cache is None or cache[_MATRIX] is not matrix:
        forward = _rust.CsrGraph(
            np.asarray(matrix.indptr, dtype=np.int32),
            np.asarray(matrix.indices, dtype=np.int32),
            np.asarray(matrix.data, dtype=np.float32),
        )
        cache = urban_graph._csr_cache = [
            matrix,
            forward,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
        ]  # pylint: disable=protected-access
    return cache


def _csr_graph(urban_graph, *, reverse):
    """The cached Rust graph, or its transpose for reverse searches of a directed graph."""
    cache = _cache(urban_graph)
    if not (reverse and urban_graph.is_directed):
        return cache[_FORWARD]
    if cache[_REVERSE] is None:
        cache[_REVERSE] = cache[_FORWARD].transpose()
    return cache[_REVERSE]


def _hierarchy(urban_graph, *, build):
    """Contraction hierarchy of the cached forward graph (built once per adjacency matrix), or None.

    Kept next to the Rust graph, so it is dropped with it whenever the matrix is rebuilt (another weight,
    edited edges, scenario edits).
    """
    cache = _cache(urban_graph)
    if cache[_HIERARCHY] is None and build:
        cache[_HIERARCHY] = cache[_FORWARD].contract()
    return cache[_HIERARCHY]


def _turn_graph(urban_graph, weight, turns):
    """The turn graph of the prepared matrix for ``turns`` (cost, angle); the last one is kept with the matrix."""
    cache = _cache(urban_graph)
    geometry = np.asarray(urban_graph.edges_gdf.geometry.values)
    kept = cache[_TURNS]
    if kept is None or kept[0] != turns or _array_id(kept[1]) != _array_id(geometry):
        cache[_TURNS] = kept = (turns, geometry, TurnGraph(urban_graph, weight, *turns))
    return kept[2]


def _has_hierarchy(urban_graph, weight):
    """Whether a contraction hierarchy was built for the current matrix of ``weight``."""
    return _already_validated(urban_graph, weight) and _hierarchy(urban_graph, build=False) is not None


def _array_id(values):
    """Identity of the memory behind a column: changes when the column is replaced, not when edited in place."""
    interface = values.__array_interface__
    return interface["data"][0], interface["shape"], interface["typestr"]


def _matrix_source(urban_graph, weight):
    """Everything the adjacency matrix of ``weight`` is built from.

    The direction settings, copies of the ``u``, ``v``, weight and direction columns, and the identity of the
    memory behind ``u`` and ``v``.
    """
    edges = urban_graph.edges_gdf
    column = urban_graph.edge_direction_column if urban_graph.is_directed else None
    names = ["u", "v", weight] + ([column] if column is not None else [])
    arrays = tuple(edges[name].to_numpy() for name in names)
    copies = tuple(np.array(values, copy=True) for values in arrays)
    return weight, urban_graph.is_directed, column, copies, (_array_id(arrays[0]), _array_id(arrays[1]))


def _equal(a, b):
    if a.shape != b.shape or a.dtype != b.dtype:
        return False
    if a.dtype.kind in "biufc":
        return bool(np.array_equal(a, b))
    return pd.Series(a, copy=False).equals(pd.Series(b, copy=False))


def _same_source(source, urban_graph, weight, *, full):
    """Whether the edge columns still hold what the cached matrix was built from.

    The weight and direction columns are compared value by value, so edits in place (``edges.loc[...] = ...``)
    are found too; this costs about 0.4 ms per million edges. ``u`` and ``v`` are compared by value only with
    ``full``; otherwise a check that their memory was not replaced is enough, because the ends of the edges are
    changed by assigning new columns or a new table.
    """
    if source is None:
        return False
    source_weight, directed, column, copies, ends = source
    current_column = urban_graph.edge_direction_column if urban_graph.is_directed else None
    if (source_weight, directed, column) != (weight, urban_graph.is_directed, current_column):
        return False
    edges = urban_graph.edges_gdf
    names = ["u", "v", weight] + ([column] if column is not None else [])
    if any(name not in edges for name in names):
        return False
    current = [edges[name].to_numpy() for name in names]
    if not full and (_array_id(current[0]), _array_id(current[1])) != ends:
        return False
    checked = range(len(names)) if full else range(2, len(names))
    return all(_equal(current[i], copies[i]) for i in checked)


def _already_validated(urban_graph, weight):
    cache = urban_graph._csr_cache  # pylint: disable=protected-access
    if cache is None or cache[_CHECKED] is None or urban_graph.adjacency_matrix is None:
        return False
    nodes_index, edges, checked_weight = cache[_CHECKED]
    return (
        cache[_MATRIX] is urban_graph.adjacency_matrix
        and urban_graph.adjacency_weight == weight == checked_weight
        and nodes_index is urban_graph.nodes_gdf.index
        and edges is urban_graph.edges_gdf
        and _same_source(cache[_SOURCE], urban_graph, weight, full=False)
    )


def _prepare_graph(urban_graph, *, weight, cutoff, reverse):
    if not isinstance(urban_graph, UrbanGraph):
        raise TypeError(f"graph must be UrbanGraph, got {type(urban_graph).__name__}")
    _resolve_cutoff(cutoff)
    if _already_validated(urban_graph, weight):
        # Same node and edge tables as the last validated call: skip the O(n + m) checks.
        return _csr_graph(urban_graph, reverse=reverse)
    nodes_index, edges = urban_graph.nodes_gdf.index, urban_graph.edges_gdf
    if len(urban_graph.nodes_gdf) == 0:
        raise ValueError("graph is empty")
    if nodes_index.has_duplicates:
        raise ValueError("graph.nodes_gdf.index must be unique")
    if weight not in edges:
        raise KeyError(f"graph.edges_gdf has no weight column {weight!r}")
    weights = edges[weight]
    if weights.isna().any() or (weights < 0).any():
        raise ValueError(f"graph.edges_gdf[{weight!r}] must contain non-negative values without NaN")
    nodelist = nodes_index.to_list()
    cache = urban_graph._csr_cache  # pylint: disable=protected-access
    # A matrix built outside this function (update_adjacency_matrix, an archive) has no recorded source and is
    # trusted; a recorded source that no longer matches the edge table means the matrix is stale.
    source = cache[_SOURCE] if cache is not None and cache[_MATRIX] is urban_graph.adjacency_matrix else None
    if (
        urban_graph.adjacency_matrix is None
        or urban_graph.adjacency_weight != weight
        or urban_graph.adjacency_nodelist != nodelist
        or (source is not None and not _same_source(source, urban_graph, weight, full=True))
    ):
        urban_graph.update_adjacency_matrix(nodelist=nodelist, weight=weight)
    cache = _cache(urban_graph)
    cache[_CHECKED] = (nodes_index, edges, weight)
    cache[_SOURCE] = _matrix_source(urban_graph, weight)
    return _csr_graph(urban_graph, reverse=reverse)


def _clock(urban_graph, matrix, *, weight, reverse, departure_time, max_transfers, min_transfer_min, arrival_time=None):
    """``matrix`` itself, or the timetable search of ``urban_graph`` leaving at ``departure_time``.

    With ``arrival_time``, ``matrix`` is the transposed graph and the search runs back from the sources: costs
    are the minutes between the latest departure that still arrives at a source by ``arrival_time`` and it.
    """
    if not require_clock(departure_time, arrival_time, max_transfers, min_transfer_min):
        return matrix
    if departure_time is not None and arrival_time is not None:
        raise ValueError("pass departure_time or arrival_time, not both")
    backward = arrival_time is not None
    clock = parse_clock(arrival_time, name="arrival_time") if backward else parse_clock(departure_time)
    boardings = max_boardings(max_transfers)
    transfer = transfer_minutes(min_transfer_min)
    if weight != "time_min":
        raise ValueError(f"searches with a timetable use weight='time_min', got {weight!r}")
    if backward and not reverse:
        raise ValueError("searches with arrival_time run back from the sources; pass reverse=True")
    if not backward and reverse:
        raise ValueError("searches with departure_time run forward from the sources; reverse must be False")
    cache = _cache(urban_graph)
    entry = cache[_TIMETABLE]
    timetable, edges = getattr(urban_graph, "timetable", None), urban_graph.edges_gdf
    if entry is None or entry[0] is not timetable or entry[1] is not edges:
        entry = cache[_TIMETABLE] = (timetable, edges, {})
    if backward not in entry[2]:
        entry[2][backward] = compile_timetable(urban_graph, matrix, backward=backward)
    compiled, horizon = entry[2][backward]
    if backward:
        if clock > horizon:
            raise ValueError(f"arrival_time is later than the timetable allows ({horizon:.0f} minutes)")
        clock = horizon - clock
    name = "arrival_time" if backward else "departure_time"
    return clock_search(compiled, clock, boardings, transfer, name=name, horizon=horizon if backward else None)


def _search_graph(
    urban_graph,
    *,
    weight,
    cutoff,
    reverse,
    departure_time=None,
    arrival_time=None,
    max_transfers=None,
    min_transfer_min=None,
):
    """The matrix searched by distance kernels: static, or the timetable leaving or arriving at a time."""
    csr = _prepare_graph(urban_graph, weight=weight, cutoff=cutoff, reverse=reverse)
    return _clock(
        urban_graph,
        csr,
        weight=weight,
        reverse=reverse,
        departure_time=departure_time,
        max_transfers=max_transfers,
        min_transfer_min=min_transfer_min,
        arrival_time=arrival_time,
    )


def _node_coordinates(graph):
    """Planar x and y of the nodes in matrix order (cached with the matrix while the nodes table stays)."""
    cache = _cache(graph)
    nodes = graph.nodes_gdf
    stored = cache[_COORDS]
    if stored is not None and stored[0] is nodes and stored[1] is nodes.geometry.array:
        return stored[2], stored[3]
    geometry = nodes.geometry.reindex(graph.adjacency_nodelist)
    if geometry.isna().any() or geometry.is_empty.any() or (geometry.geom_type != "Point").any():
        raise ValueError("method='astar' needs a point geometry for every node")
    xs = np.ascontiguousarray(geometry.x.to_numpy(dtype=np.float64))
    ys = np.ascontiguousarray(geometry.y.to_numpy(dtype=np.float64))
    if not (np.isfinite(xs).all() and np.isfinite(ys).all()):
        raise ValueError("method='astar' needs finite node coordinates")
    cache[_COORDS] = (nodes, nodes.geometry.array, xs, ys)
    return xs, ys


def _landmarks(graph, max_workers=None):
    """Landmark tables of the current matrix for ALT searches, built on first use and cached with it."""
    cache = _cache(graph)
    if cache[_LANDMARKS] is None:
        cache[_LANDMARKS] = {}
    table = cache[_LANDMARKS].get(ALT_LANDMARKS)
    if table is None:
        table = cache[_FORWARD].landmarks(_csr_graph(graph, reverse=True), ALT_LANDMARKS, max_workers)
        cache[_LANDMARKS][ALT_LANDMARKS] = table
    return table


def _check_pair_method(method):
    if method not in PAIR_METHODS:
        raise ValueError(f"method must be one of {PAIR_METHODS}, got {method!r}")


def _kernel_pairs(graph, sources, targets, *, cutoff, method, routes, max_workers):
    """Costs and routes of the pairs sources[i] -> targets[i] (positions) by a point-to-point search.

    The caller has prepared the graph for the weight (``_prepare_graph``).
    """
    matrix = _csr_graph(graph, reverse=False)
    sources = np.ascontiguousarray(sources, dtype=np.int32)
    targets = np.ascontiguousarray(targets, dtype=np.int32)
    if method == "astar":
        xs, ys = _node_coordinates(graph)
        result, _ = matrix.astar_pairs(xs, ys, sources, targets, _cutoff_float(cutoff), routes, max_workers)
        return result
    if method == "alt":
        table = _landmarks(graph, max_workers)
        return matrix.alt_pairs(table, sources, targets, _cutoff_float(cutoff), routes, max_workers)
    if method == "bidirectional":
        reverse = _csr_graph(graph, reverse=True)
        return matrix.shortest_pairs(reverse, sources, targets, _cutoff_float(cutoff), routes, max_workers)
    # One-sided searches, one per unique source, each stopping at its own targets.
    unique_sources, inverse = np.unique(sources, return_inverse=True)
    order, offsets = _groups(inverse, len(unique_sources))
    searches = _search_many(
        matrix,
        unique_sources,
        targets[order],
        cutoff,
        "both" if routes else "distances",
        max_workers,
        None,
        target_offsets=offsets,
    )
    costs = np.full(len(sources), np.inf, dtype=np.float32)
    paths = [np.empty(0, dtype=np.int32)] * len(sources)
    for tree_index, search in enumerate(searches):
        rows = order[offsets[tree_index] : offsets[tree_index + 1]]
        costs[rows] = _lookup(search, targets[rows])
        if routes:
            # pylint: disable-next=unpacking-non-sequence
            flat, bounds = _rust.reconstruct_paths(search[0], search[2], targets[rows], False)
            for row, start, end in zip(rows, bounds[:-1], bounds[1:]):
                paths[row] = flat[start:end]
    if not routes:
        return costs, np.empty(0, dtype=np.int32), np.empty(0, dtype=np.int64)
    lengths = np.array([len(path) for path in paths], dtype=np.int64)
    bounds = np.zeros(len(paths) + 1, dtype=np.int64)
    np.cumsum(lengths, out=bounds[1:])
    flat = np.concatenate(paths) if paths else np.empty(0, dtype=np.int32)
    return costs, flat.astype(np.int32, copy=False), bounds


def _node_ids(graph):
    """Node ids in matrix order as an object array (cached with the matrix; treat it as read-only)."""
    cache = graph._csr_cache  # pylint: disable=protected-access
    if cache is not None and cache[_MATRIX] is graph.adjacency_matrix and cache[_NODE_IDS] is not None:
        return cache[_NODE_IDS]
    result = np.empty(len(graph.adjacency_nodelist), dtype=object)
    result[:] = graph.adjacency_nodelist
    if cache is not None and cache[_MATRIX] is graph.adjacency_matrix:
        cache[_NODE_IDS] = result
    return result


def _sources(graph, nodes, gdf, column):
    return resolve_graph_nodes_input(
        urban_graph=graph,
        nodes=nodes,
        gdf=gdf,
        graph_node_column=column,
        nodes_name="source_nodes",
        gdf_name="gdf_sources",
    )


def _kernel_search_many(graph, *args):
    """One Rust search per source (a module-level seam, so tests can observe the kernel calls)."""
    return graph.search_many(*args)


def _search_many(graph, sources, targets, cutoff, output, max_workers, batch_size, *, target_offsets=None):
    # Source i searches for targets[starts[i]:ends[i]]; without offsets all
    # sources share the whole array, so it is never copied per source.
    targets = np.ascontiguousarray(targets, dtype=np.int32)
    if target_offsets is None:
        starts, ends = np.zeros(len(sources), dtype=np.int64), np.full(len(sources), len(targets), dtype=np.int64)
    else:
        starts, ends = target_offsets[:-1], target_offsets[1:]
    searches = []
    step = len(sources) if batch_size is None else batch_size
    for start in range(0, len(sources), step):
        batch = slice(start, start + step)
        searches.extend(
            _kernel_search_many(
                graph,
                np.ascontiguousarray(sources[batch], dtype=np.int32),
                targets,
                np.ascontiguousarray(starts[batch], dtype=np.int64),
                np.ascontiguousarray(ends[batch], dtype=np.int64),
                _cutoff_float(cutoff),
                output != "distances",
                max_workers,
            )
        )
    return searches


def _window_cutoffs(window, cutoff):
    """Cutoff of each sampled search and cutoff of the reduced costs.

    ``"min"`` and ``"max"`` keep their value when the samples above the cutoff are set to infinity, so their
    searches can stop at the cutoff. The mean and the percentiles cannot: one departure beyond the cutoff makes the
    mean infinite, and a percentile between two samples is interpolated towards the slower one. Their searches run
    without the cutoff, which is applied to the statistic instead.
    """
    if cutoff is not None and window.stat not in ("min", "max"):
        return None, float(cutoff)
    return cutoff, None


def _beyond(values, cutoff):
    """Costs above ``cutoff`` set to infinity."""
    if cutoff is None:
        return values
    with np.errstate(invalid="ignore"):
        return np.where(values > cutoff, np.inf, values).astype(values.dtype, copy=False)


def _window_distances(window, samples, *, all_nodes=None, sparse_output=False, cutoff=None):
    """Reduce costs in their input order, aligning implicit targets by graph node order.

    ``cutoff`` applies to the reduced costs (see :func:`_window_cutoffs`); an implicit target is then kept if some
    sample reaches it within the cutoff.
    """
    first = samples[0]
    if isinstance(first, np.ndarray):
        values = _beyond(window.reduce(samples), cutoff).astype(first.dtype, copy=False)
        if sparse_output:
            rows, cols = np.where(np.isfinite(values))
            return sparse.csr_array((values[rows, cols], (rows, cols)), shape=values.shape)
        return values

    series = isinstance(first, pd.Series)
    axis = 0 if series else 1
    frame_dtype = None if series else next((sample.dtypes.iloc[0] for sample in samples if len(sample.columns)), None)
    if all_nodes is not None:
        if cutoff is None:
            reached = np.concatenate([sample.axes[axis].to_numpy(dtype=object) for sample in samples])
        else:
            reached = np.concatenate(
                [
                    sample.axes[axis].to_numpy(dtype=object)[
                        np.asarray(sample.to_numpy() <= cutoff).reshape(-1, len(sample.axes[axis])).any(axis=0)
                    ]
                    for sample in samples
                ]
            )
        labels = all_nodes[all_nodes.isin(reached)]
        samples = [sample.reindex(labels, axis=axis, fill_value=np.inf) for sample in samples]
    values = _beyond(window.reduce(sample.to_numpy() for sample in samples), cutoff)
    if series:
        return _distance_series(values, samples[0].index, first.dtype.subtype, first.attrs, name=first.name)
    result = pd.DataFrame(values, index=first.index, columns=samples[0].columns)
    if frame_dtype is not None:
        result = result.astype(frame_dtype)
    result.attrs.update(first.attrs)
    return result


def _window_owners(graph, owners, index):
    """Most frequent reachable owner, breaking ties by graph node order."""
    node_index = graph.nodes_gdf.index
    positions = pd.DataFrame([node_index.get_indexer(owner.reindex(index)) for owner in owners])
    most_frequent = positions.where(positions >= 0).mode().iloc[:1].to_numpy(dtype=np.intp).ravel()
    return pd.Series(_node_ids(graph)[most_frequent], index=index, name="source_node", dtype=object)


def _series_search(
    graph,
    sources,
    *,
    target_nodes,
    weight,
    cutoff,
    reverse,
    output,
    path_storage,
    dtype,
    distance_format,
    nearest=False,
    departure_time=None,
    max_transfers=None,
    min_transfer_min=None,
    arrival_time=None,
    window=None,
):
    if window is not None:
        search_cutoff, reduced_cutoff = _window_cutoffs(window, cutoff)
        search_at = partial(
            _series_search,
            graph,
            sources,
            target_nodes=None if target_nodes is None else list(target_nodes),
            weight=weight,
            cutoff=search_cutoff,
            reverse=reverse,
            output=output,
            path_storage=path_storage,
            dtype=dtype,
            distance_format=distance_format,
            nearest=nearest,
            max_transfers=max_transfers,
            min_transfer_min=min_transfer_min,
        )
        distances, owners = zip(*(search_at(**times) for times in window.options()))
        implicit = target_nodes is None and distance_format == "frame"
        all_nodes = pd.Index(_node_ids(graph), name="node") if implicit else None
        reduced = _window_distances(window, distances, all_nodes=all_nodes, cutoff=reduced_cutoff)
        return reduced, _window_owners(graph, owners, reduced.index) if nearest else None

    matrix = _prepare_graph(graph, weight=weight, cutoff=cutoff, reverse=reverse)
    matrix = _clock(
        graph,
        matrix,
        weight=weight,
        reverse=reverse,
        departure_time=departure_time,
        max_transfers=max_transfers,
        min_transfer_min=min_transfer_min,
        arrival_time=arrival_time,
    )
    source_positions = np.unique(_positions(graph, sources.to_numpy()))
    target_positions, index = _targets(graph, target_nodes)
    search = matrix.search(source_positions, target_positions, _cutoff_float(cutoff), output != "distances")
    distances = None
    if index is None and distance_format == "dense":
        distances = np.full(len(graph.nodes_gdf), np.inf, dtype=dtype)
        distances[search[0]] = search[1]
        if output == "distances":
            return distances, None
        target_positions = np.arange(len(graph.nodes_gdf), dtype=np.int32)
        index = pd.Index(graph.nodes_gdf.index.to_numpy(), name="node")
    else:
        if index is None:
            target_positions = search[0]
            index = pd.Index(_node_ids(graph)[target_positions], name="node")
        if output != "paths":
            distances = _lookup(search, target_positions, dtype=dtype if distance_format == "dense" else np.float32)
    attrs = {"source_nodes": sources.copy()}
    if distances is not None and distance_format == "frame":
        distances = _distance_series(distances, index, dtype, attrs)
    store = (
        None
        if output == "distances"
        else _store(
            [search],
            _node_ids(graph),
            np.zeros(1, dtype=np.int32),
            source_positions,
            target_positions,
            index,
            None,
            layout="series",
            reverse=reverse and graph.is_directed,
            attrs=attrs,
        )
    )
    owners = None
    if nearest:
        owner_positions = _lookup(search, target_positions, field=3, fill=-1, dtype=np.int32)
        ids = _node_ids(graph)
        owners = pd.Series(
            [ids[p] if p >= 0 else None for p in owner_positions], index=index, name="source_node", dtype=object
        )
    return _finish(output, distances, store, path_storage, owners), owners


def single_source_dijkstra(
    urban_graph: UrbanGraph,
    source_node: Any,
    *,
    target_nodes: Iterable[Any] | None = None,
    weight: Literal["length_meter", "time_min"] = "time_min",
    cutoff: float | None = None,
    reverse: bool = False,
    output: Output = "both",
    path_storage: PathStorage = "eager",
    dtype: np.dtype = np.float32,
    distance_format: DistanceFormat = "frame",
    departure_time: Any = None,
    max_transfers: int | None = None,
    min_transfer_min: float | None = None,
    arrival_time: Any = None,
    stat: WindowStat | None = None,
) -> pd.Series | ShortestPathResult | np.ndarray:
    """Search from one node; return distances, paths, or both from one traversal.

    Args:
        urban_graph: Urban graph to search.
        source_node: Source graph node id.
        target_nodes: Requested target ids, or None for all reachable nodes.
            Explicit targets retain their order, including unreachable targets.
        weight: Non-negative edge cost in minutes for time_min or metres for length_meter.
        cutoff: Inclusive maximum total cost. None means no limit.
        reverse: Search the reversed directed graph; routes are returned in the
            original graph direction, from a target towards the source.
        output: distances, paths, or both (a ShortestPathResult).
        path_storage: eager creates paths immediately; lazy requires output=both
            and reconstructs routes through result.get_path(target).
        dtype: Returned distance dtype. Kernel arithmetic remains float32.
        distance_format: ``"frame"`` (default) returns a pandas Series for distances.
            With ``output="distances"`` or ``"both"``, ``"dense"`` uses a one-dimensional
            NumPy array in target order with ``np.inf`` for unreachable or out-of-cutoff nodes.
            With ``target_nodes=None``, it covers all nodes in ``nodes_gdf`` order.
            With ``"both"``, the path Series follows the same order and keeps the node labels.
            ``"sparse"`` is available only for matrix results.
        departure_time: Leave the sources at this time of the service day (``"08:00"``, ``"25:10:00"``,
            a ``datetime.time`` or minutes after midnight) and follow ``urban_graph.timetable``: a travel edge
            is taken by the next trip, and costs are minutes after the departure. Needs ``weight="time_min"``,
            a directed graph with a timetable and ``reverse=False``. None (default) uses the static weights.
        max_transfers: With ``departure_time`` or ``arrival_time``, the most transfers a route may make (None:
            any).
        min_transfer_min: Minimum minutes (non-negative) from reaching the platform to boarding each
            subsequent vehicle. The first boarding is exempt. Requires ``departure_time`` or ``arrival_time``.
        arrival_time: Arrive at the sources by this time instead (same formats as ``departure_time``; needs
            ``reverse=True``): the search runs back along the timetable, and the cost of a node is the minutes
            between the latest departure from it that still arrives in time and ``arrival_time``.
        stat: Statistic for a ``departure_time`` or ``arrival_time`` window. Pass ``(start, end)`` or
            ``(start, end, step)`` to sample from start up to but excluding end. The positive step is in
            minutes (default 1). Windows require ``output="distances"``. Choose ``"mean"`` (default),
            ``"median"``, ``"min"``, ``"max"`` or a percentile from 0 to 100. Unreachable samples count as
            infinity. With ``cutoff``, the mean and the percentiles are taken over searches without the cutoff and
            the cutoff applies to the statistic, so a target with one slow departure is not lost; ``"min"`` and
            ``"max"`` stop each search at the cutoff, which gives the same result faster. An implicit target is
            included in a Series if it is reachable within the cutoff at any sampled time.

    Returns:
        A sparse Series, a one-dimensional distance array, or a ShortestPathResult.
        Missing costs and paths are inf and None, respectively.

    Examples:
        >>> import iduedu
        >>> walk = iduedu.load_example("walk")
        >>> homes = iduedu.load_example("buildings").nlargest(1, "resident_number")
        >>> start = walk.nearest_nodes(homes).iloc[0]
        >>> minutes = iduedu.single_source_dijkstra(walk, start, output="distances", cutoff=10)
        >>> print(f"{len(minutes)} nodes within {minutes.max():.0f} minutes of the house")
        1018 nodes within 10 minutes of the house
    """
    window = clock_window(departure_time, arrival_time, stat, output=output)
    _validate_options(output, path_storage)
    _validate_distance_format(distance_format, output, one_dimensional="single-source results")
    sources = _sources(urban_graph, [source_node], None, "graph_node_id")
    return _series_search(
        urban_graph,
        sources,
        target_nodes=target_nodes,
        weight=weight,
        cutoff=cutoff,
        reverse=reverse,
        output=output,
        path_storage=path_storage,
        dtype=dtype,
        distance_format=distance_format,
        departure_time=departure_time,
        max_transfers=max_transfers,
        min_transfer_min=min_transfer_min,
        arrival_time=arrival_time,
        window=window,
    )[0]


def multi_source_dijkstra(
    urban_graph: UrbanGraph,
    *,
    source_nodes: Iterable[Any] | None = None,
    gdf_sources: pd.DataFrame | None = None,
    graph_node_column: str = "graph_node_id",
    target_nodes: Iterable[Any] | None = None,
    weight: Literal["length_meter", "time_min"] = "time_min",
    cutoff: float | None = None,
    reverse: bool = False,
    output: Output = "both",
    path_storage: PathStorage = "eager",
    dtype: np.dtype = np.float32,
    distance_format: DistanceFormat = "frame",
    departure_time: Any = None,
    max_transfers: int | None = None,
    min_transfer_min: float | None = None,
    arrival_time: Any = None,
    stat: WindowStat | None = None,
) -> pd.Series | ShortestPathResult | np.ndarray:
    """Search from the nearest member of one combined source set.

    Options and Series results follow single_source_dijkstra. Supply either
    source_nodes or gdf_sources; geometries without graph_node_column are
    matched to nearest graph nodes. A combined result also exposes
    ``nearest_sources`` as a pandas Series in distance order, with target node
    labels in every format and None for unreachable targets. Ties choose the source appearing
    first in graph node order. This differs from dijkstra_parallel, which
    runs an independent search for each source.

    With ``output="distances"`` or ``"both"``, ``distance_format="dense"`` uses a
    one-dimensional NumPy array with ``np.inf`` for unreachable or out-of-cutoff nodes. With
    ``target_nodes=None``, it covers all nodes in ``nodes_gdf`` order. The default
    ``"frame"`` returns a Series. ``"sparse"`` is available only for matrix results.
    Timetable options, including time windows and ``stat``, follow :func:`single_source_dijkstra`.
    All sources leave at the same departure time.

    Examples:
        >>> import iduedu
        >>> walk = iduedu.load_example("walk")
        >>> stops = walk.nodes_gdf.sample(20, random_state=1).index  # nodes of twenty places
        >>> minutes = iduedu.multi_source_dijkstra(walk, source_nodes=stops, output="distances", cutoff=5)
        >>> print(f"{len(minutes) / len(walk.nodes_gdf):.0%} of the nodes are within 5 minutes of the nearest place")
        27% of the nodes are within 5 minutes of the nearest place
    """
    window = clock_window(departure_time, arrival_time, stat, output=output)
    _validate_options(output, path_storage)
    _validate_distance_format(distance_format, output, one_dimensional="multi-source results")
    sources = _sources(urban_graph, source_nodes, gdf_sources, graph_node_column)
    return _series_search(
        urban_graph,
        sources,
        target_nodes=target_nodes,
        weight=weight,
        cutoff=cutoff,
        reverse=reverse,
        output=output,
        path_storage=path_storage,
        dtype=dtype,
        distance_format=distance_format,
        nearest=output == "both",
        departure_time=departure_time,
        max_transfers=max_transfers,
        min_transfer_min=min_transfer_min,
        arrival_time=arrival_time,
        window=window,
    )[0]


def dijkstra_parallel(
    urban_graph: UrbanGraph,
    *,
    source_nodes: Iterable[Any] | None = None,
    gdf_sources: pd.DataFrame | None = None,
    graph_node_column: str = "graph_node_id",
    target_nodes: Iterable[Any] | None = None,
    weight: Literal["length_meter", "time_min"] = "time_min",
    cutoff: float | None = None,
    reverse: bool = False,
    output: Output = "both",
    path_storage: PathStorage = "eager",
    dtype: np.dtype = np.float32,
    max_workers: int | None = None,
    batch_size: int | None = None,
    distance_format: DistanceFormat = "frame",
    departure_time: Any = None,
    max_transfers: int | None = None,
    min_transfer_min: float | None = None,
    arrival_time: Any = None,
    stat: WindowStat | None = None,
) -> RoutingOutput:
    """Run independent searches, sharing work for sources mapped to the same node.

    Returns one row per input source. The default frame format uses columns for
    target_nodes, or the union of reachable nodes when target_nodes is None.
    Source object labels and repeated node ids are preserved. Other options
    follow single_source_dijkstra. max_workers caps the worker threads (default:
    one per CPU). batch_size limits searches in flight; retained
    results and lazy trees still consume memory across all batches.

    With ``output="distances"`` or ``"both"``, ``distance_format="dense"`` uses a NumPy array
    with ``np.inf`` for unreachable or out-of-cutoff pairs. ``"sparse"`` returns a
    SciPy CSR array storing reachable pairs, including explicit zeros. An absent
    entry means unreachable, so never call ``eliminate_zeros``. Use ``.tocoo()``
    for triples.
    The default ``"frame"`` returns a pandas table. Array formats preserve input
    order and duplicates. With ``target_nodes=None``, column ``j`` corresponds to
    ``nodes_gdf.index[j]`` in the distance array and its path table. Dense distances
    allocate one row per source across all nodes. The eager path table also
    spans all nodes, so prefer ``path_storage="lazy"`` for individual route lookups.
    Timetable options, including time windows and ``stat``, follow :func:`single_source_dijkstra`.

    Examples:
        >>> import iduedu
        >>> walk = iduedu.load_example("walk")
        >>> buildings = iduedu.load_example("buildings")
        >>> homes = walk.nearest_nodes(buildings.nlargest(3, "resident_number"))
        >>> minutes = iduedu.dijkstra_parallel(walk, source_nodes=homes, output="distances", cutoff=10)
        >>> (minutes.sparse.to_dense() <= 10).sum(axis=1).tolist()  # nodes within 10 minutes of every house
        [1018, 211, 1527]
    """
    window = clock_window(departure_time, arrival_time, stat, output=output)
    _validate_options(output, path_storage, max_workers, batch_size)
    _validate_distance_format(distance_format, output)
    sources = _sources(urban_graph, source_nodes, gdf_sources, graph_node_column)
    return _parallel_search(
        urban_graph,
        sources,
        target_nodes=target_nodes,
        weight=weight,
        cutoff=cutoff,
        reverse=reverse,
        output=output,
        path_storage=path_storage,
        dtype=dtype,
        max_workers=max_workers,
        batch_size=batch_size,
        distance_format=distance_format,
        departure_time=departure_time,
        max_transfers=max_transfers,
        min_transfer_min=min_transfer_min,
        arrival_time=arrival_time,
        window=window,
    )


def _parallel_search(
    urban_graph,
    sources,
    *,
    target_nodes,
    weight,
    cutoff,
    reverse,
    output,
    path_storage,
    dtype,
    max_workers,
    batch_size,
    distance_format,
    max_transfers,
    min_transfer_min,
    departure_time=None,
    arrival_time=None,
    window=None,
):
    if window is not None:
        sparse_output = distance_format == "sparse"
        search_cutoff, reduced_cutoff = _window_cutoffs(window, cutoff)
        search_at = partial(
            _parallel_search,
            urban_graph,
            sources,
            target_nodes=None if target_nodes is None else list(target_nodes),
            weight=weight,
            cutoff=search_cutoff,
            reverse=reverse,
            output=output,
            path_storage=path_storage,
            dtype=dtype,
            max_workers=max_workers,
            batch_size=batch_size,
            distance_format="dense" if sparse_output else distance_format,
            max_transfers=max_transfers,
            min_transfer_min=min_transfer_min,
        )
        samples = [search_at(**times) for times in window.options()]
        implicit = target_nodes is None and distance_format == "frame"
        all_nodes = pd.Index(_node_ids(urban_graph), name="node") if implicit else None
        return _window_distances(
            window, samples, all_nodes=all_nodes, sparse_output=sparse_output, cutoff=reduced_cutoff
        )

    matrix = _prepare_graph(urban_graph, weight=weight, cutoff=cutoff, reverse=reverse)
    matrix = _clock(
        urban_graph,
        matrix,
        weight=weight,
        reverse=reverse,
        departure_time=departure_time,
        max_transfers=max_transfers,
        min_transfer_min=min_transfer_min,
        arrival_time=arrival_time,
    )
    source_positions = _positions(urban_graph, sources.to_numpy())
    unique_sources, inverse = np.unique(source_positions, return_inverse=True)
    target_positions, columns = _targets(urban_graph, target_nodes)
    searches = _search_many(matrix, unique_sources, target_positions, cutoff, output, max_workers, batch_size)
    all_nodes = columns is None and distance_format != "frame"
    if columns is None:
        if all_nodes:
            columns = pd.Index(urban_graph.nodes_gdf.index.to_numpy(), name="node")
            if output == "both":
                target_positions = np.arange(len(columns), dtype=np.int32)
        else:
            target_positions = np.unique(np.concatenate([search[0] for search in searches]))
            columns = pd.Index(_node_ids(urban_graph)[target_positions], name="node")
    attrs = {"source_nodes": sources.copy()}
    distances = None
    if output != "paths":
        costs = _distance_csr(searches, None if all_nodes else target_positions, inverse, node_count=len(columns))
        distances = _distance_table(costs, sources.index, columns, dtype, attrs, distance_format)
    store = (
        None
        if output == "distances"
        else _store(
            searches,
            _node_ids(urban_graph),
            inverse,
            source_positions,
            target_positions,
            sources.index,
            columns,
            reverse=reverse and urban_graph.is_directed,
            attrs=attrs,
        )
    )
    return _finish(output, distances, store, path_storage)


def _resolve_od(graph, origin_nodes, destination_nodes, gdf_origins, gdf_destinations, graph_node_column):
    if (gdf_origins is not None and graph_node_column not in gdf_origins.columns) or (
        gdf_destinations is not None and graph_node_column not in gdf_destinations.columns
    ):
        config.logger.debug(
            "OD matrix uses nearest graph nodes. Project objects into UrbanGraph for precise distances."
        )
    origins = resolve_graph_nodes_input(
        urban_graph=graph,
        nodes=origin_nodes,
        gdf=gdf_origins,
        graph_node_column=graph_node_column,
        nodes_name="origin_nodes",
        gdf_name="gdf_origins",
    )
    destinations = resolve_graph_nodes_input(
        urban_graph=graph,
        nodes=destination_nodes,
        gdf=gdf_destinations,
        graph_node_column=graph_node_column,
        nodes_name="destination_nodes",
        gdf_name="gdf_destinations",
    )
    return origins, destinations


def _check_od_method(mode, method, output="distances"):
    if method not in ("auto", "ch") + PAIR_METHODS:
        raise ValueError(f"method must be 'auto', 'ch' or one of {PAIR_METHODS}, got {method!r}")
    if mode == "all_to_all" and method not in ("auto", "dijkstra", "ch"):
        raise ValueError("mode='all_to_all' takes method 'auto', 'dijkstra' or 'ch'")
    if method == "ch" and (mode != "all_to_all" or output != "distances"):
        raise ValueError("method='ch' gives all-to-all distances only: use mode='all_to_all', output='distances'")


def _od_hierarchy(graph, origins, destinations, *, weight, dtype, cutoff, max_workers, distance_format):
    """All-to-all costs from the contraction hierarchy: upward searches joined through buckets."""
    _prepare_graph(graph, weight=weight, cutoff=cutoff, reverse=False)
    hierarchy = _hierarchy(graph, build=True)
    origin_sources, origin_inverse = np.unique(_positions(graph, origins.to_numpy()), return_inverse=True)
    target_nodes, target_inverse = np.unique(_positions(graph, destinations.to_numpy()), return_inverse=True)
    costs = hierarchy.distance_matrix(
        origin_sources.astype(np.int32), target_nodes.astype(np.int32), _cutoff_float(cutoff), max_workers
    )[np.ix_(origin_inverse, target_inverse)]
    if distance_format == "dense":
        return costs.astype(dtype, copy=False)
    rows, cols = np.nonzero(np.isfinite(costs))
    matrix = sparse.csr_matrix((costs[rows, cols], (rows, cols)), shape=costs.shape)
    attrs = {"origin_nodes": origins.copy(), "destination_nodes": destinations.copy()}
    return _distance_table(matrix, origins.index, destinations.index, dtype, attrs, distance_format)


def _od_pairs(
    graph, origins, destinations, *, weight, dtype, cutoff, max_workers, output, path_storage, method, distance_format
):
    """Pairwise OD table from point-to-point searches, one per pair."""
    _prepare_graph(graph, weight=weight, cutoff=cutoff, reverse=False)
    origin_positions = _positions(graph, origins.to_numpy())
    destination_positions = _positions(graph, destinations.to_numpy())
    costs, flat, offsets = _kernel_pairs(
        graph,
        origin_positions,
        destination_positions,
        cutoff=cutoff,
        method=method,
        routes=output != "distances",
        max_workers=max_workers,
    )
    distances = costs.astype(dtype, copy=False) if distance_format == "dense" else None
    if distances is not None and output == "distances":
        return distances
    attrs = {"origin_nodes": origins.copy(), "destination_nodes": destinations.copy()}
    index = pd.MultiIndex.from_arrays([origins.index, destinations.index], names=["origin", "destination"])
    if output != "paths" and distance_format == "frame":
        distances = _distance_series(costs, index, dtype, attrs).to_frame()
    store = None
    if output != "distances":
        store = _PathStore(
            _RouteList(flat, offsets),
            _node_ids(graph),
            np.arange(len(index), dtype=np.int64),
            origin_positions,
            destination_positions,
            index.copy(),
            pd.Index(["path"]),
            layout="pairwise",
            attrs=attrs,
        )
    return _finish(output, distances, store, path_storage)


def _clock_method(method):
    """Pairwise method of a departure-time OD table: only per-origin searches follow the timetable."""
    if method not in ("auto", "dijkstra"):
        raise ValueError(f"OD tables with departure_time use method='dijkstra', got {method!r}")
    return "dijkstra"


def _od_resolved(
    graph,
    origins,
    destinations,
    *,
    weight,
    dtype,
    cutoff,
    max_workers,
    batch_size,
    output,
    path_storage,
    mode,
    distance_format,
    method="auto",
    departure_time=None,
    max_transfers=None,
    min_transfer_min=None,
    arrival_time=None,
    window=None,
    turns=None,
):
    if window is not None:
        sparse_output = distance_format == "sparse"
        search_cutoff, reduced_cutoff = _window_cutoffs(window, cutoff)
        search_at = partial(
            _od_resolved,
            graph,
            origins,
            destinations,
            weight=weight,
            dtype=dtype,
            cutoff=search_cutoff,
            max_workers=max_workers,
            batch_size=batch_size,
            output=output,
            path_storage=path_storage,
            mode=mode,
            distance_format="dense" if sparse_output else distance_format,
            method=method,
            max_transfers=max_transfers,
            min_transfer_min=min_transfer_min,
        )
        samples = [search_at(**times) for times in window.options()]
        return _window_distances(window, samples, sparse_output=sparse_output, cutoff=reduced_cutoff)

    if mode not in {"all_to_all", "pairwise"}:
        raise ValueError("mode must be 'all_to_all' or 'pairwise'")
    if mode == "pairwise" and len(origins) != len(destinations):
        raise ValueError("pairwise mode requires the same number of origins and destinations")
    _check_od_method(mode, method, output)
    clock = require_clock(departure_time, arrival_time, max_transfers, min_transfer_min)
    if clock:
        method = _clock_method(method)
        if arrival_time is not None and mode == "pairwise":
            raise ValueError("pairwise OD tables with arrival_time are not supported yet; use mode='all_to_all'")
    if turns is not None:
        if method not in ("auto", "dijkstra"):
            raise ValueError(f"turn_cost needs method='auto' or 'dijkstra', got {method!r}")
        if output != "distances":
            raise ValueError("turn_cost gives distances only; use shortest_path for the route of a pair")
        method = "dijkstra"
    if (
        method == "auto"
        and mode == "all_to_all"
        and output == "distances"
        and not clock
        and _has_hierarchy(graph, weight)
    ):
        # A hierarchy built earlier for this matrix answers the table faster than a search per source.
        method = "ch"
    if method == "ch":
        return _od_hierarchy(
            graph,
            origins,
            destinations,
            weight=weight,
            dtype=dtype,
            cutoff=cutoff,
            max_workers=max_workers,
            distance_format=distance_format,
        )
    if mode == "pairwise" and method == "auto":
        method = _auto_pair_method(origins)
    if mode == "pairwise" and method != "dijkstra":
        return _od_pairs(
            graph,
            origins,
            destinations,
            weight=weight,
            dtype=dtype,
            cutoff=cutoff,
            max_workers=max_workers,
            output=output,
            path_storage=path_storage,
            method=method,
            distance_format=distance_format,
        )
    # Searching back from the destinations answers another question once trips leave at fixed times.
    transposed = arrival_time is not None or (
        departure_time is None and mode == "all_to_all" and destinations.nunique() < origins.nunique()
    )
    matrix = _prepare_graph(graph, weight=weight, cutoff=cutoff, reverse=transposed)
    matrix = _clock(
        graph,
        matrix,
        weight=weight,
        reverse=transposed,
        departure_time=departure_time,
        max_transfers=max_transfers,
        min_transfer_min=min_transfer_min,
        arrival_time=arrival_time,
    )
    origin_positions = _positions(graph, origins.to_numpy())
    destination_positions = _positions(graph, destinations.to_numpy())
    if turns is not None:
        graph_with_turns = _turn_graph(graph, weight, turns)
        matrix = graph_with_turns.reverse if transposed else graph_with_turns.csr
        destination_positions = destination_positions + graph_with_turns.homes
    calc_origins, calc_targets = (
        (destination_positions, origin_positions) if transposed else (origin_positions, destination_positions)
    )
    unique_sources, inverse = np.unique(calc_origins, return_inverse=True)
    if mode == "pairwise":
        # Each unique origin searches only for the destinations paired with it.
        order, offsets = _groups(inverse, len(unique_sources))
        searches = _search_many(
            matrix, unique_sources, calc_targets[order], cutoff, output, max_workers, batch_size, target_offsets=offsets
        )
    else:
        searches = _search_many(
            matrix, unique_sources, np.unique(calc_targets), cutoff, output, max_workers, batch_size
        )
    values, costs, distances = None, None, None
    if output != "paths":
        if mode == "pairwise":
            values = np.full(len(origins), np.inf, dtype=np.float32)
            for tree_index, search in enumerate(searches):
                rows = order[offsets[tree_index] : offsets[tree_index + 1]]
                values[rows] = _lookup(search, destination_positions[rows])
            if distance_format == "dense":
                distances = values.astype(dtype, copy=False)
                if output == "distances":
                    return distances
        else:
            costs = _distance_csr(searches, calc_targets, inverse, transposed=transposed)

    attrs = {"origin_nodes": origins.copy(), "destination_nodes": destinations.copy()}
    index, columns = origins.index, destinations.index
    if mode == "pairwise":
        index = pd.MultiIndex.from_arrays([origins.index, destinations.index], names=["origin", "destination"])
        columns = pd.Index(["path"])
        if values is not None and distance_format == "frame":
            distances = _distance_series(values, index, dtype, attrs).to_frame()
    elif costs is not None:
        distances = _distance_table(costs, index, columns, dtype, attrs, distance_format)
    store = (
        None
        if output == "distances"
        else _store(
            searches,
            _node_ids(graph),
            inverse,
            origin_positions,
            destination_positions,
            index,
            columns,
            layout="pairwise" if mode == "pairwise" else "matrix",
            transposed=transposed,
            reverse=transposed,
            attrs=attrs,
        )
    )
    return _finish(output, distances, store, path_storage)


@renamed_parameters(origins_nodes="origin_nodes")
def od_matrix(
    urban_graph: UrbanGraph,
    *,
    gdf_origins: pd.DataFrame | None = None,
    gdf_destinations: pd.DataFrame | None = None,
    origin_nodes: Iterable[Any] | None = None,
    destination_nodes: Iterable[Any] | None = None,
    graph_node_column: str = "graph_node_id",
    weight: Literal["length_meter", "time_min"] = "time_min",
    dtype: np.dtype = np.float32,
    threshold: float | None = None,
    max_workers: int | None = None,
    cutoff: float | None = None,
    output: Output = "distances",
    path_storage: PathStorage = "eager",
    mode: Literal["all_to_all", "pairwise"] = "all_to_all",
    batch_size: int | None = None,
    method: Literal["auto", "bidirectional", "astar", "alt", "dijkstra", "ch"] = "auto",
    distance_format: DistanceFormat = "frame",
    departure_time: Any = None,
    max_transfers: int | None = None,
    min_transfer_min: float | None = None,
    arrival_time: Any = None,
    stat: WindowStat | None = None,
    turn_cost: float | None = None,
    turn_angle: float = 45.0,
) -> RoutingOutput:
    """Compute OD distances, node routes, or both with one search per unique source.

    Args:
        urban_graph: Urban graph to search.
        gdf_origins: Origin objects, using graph_node_column or nearest geometries.
        gdf_destinations: Destination objects, with the same input conventions.
        origin_nodes: Origin graph ids, as an alternative to gdf_origins.
        destination_nodes: Destination graph ids, instead of gdf_destinations.
        graph_node_column: Explicit graph node id column in object tables.
        weight: Edge cost column: time_min (minutes) or length_meter (metres).
        dtype: Returned distance dtype; kernel arithmetic remains float32.
        threshold: Compatible alias for cutoff. Passing both is an error.
        max_workers: Worker threads (default: one per CPU).
        cutoff: Inclusive maximum total cost, or None for no limit.
        output: distances (default, preserving existing calls), paths, or both.
        path_storage: eager or lazy. Lazy requires output=both and retains compact
            predecessor trees. result.get_path(origin, destination) reconstructs
            one path; result.paths materializes and caches the entire path table.
        mode: all_to_all creates matrices; pairwise matches inputs by position
            and returns a MultiIndex table with one dist or path column.
        batch_size: Maximum searches per batch. This limits working memory,
            not the full returned table or retained lazy trees. Use iter_od_matrix
            to consume bounded blocks of origin rows instead.
        method: Search of pairwise tables. ``dijkstra`` runs one search per unique
            origin that stops at its destinations; ``bidirectional``, ``astar`` and
            ``alt`` run one point-to-point search per pair (see :func:`shortest_path`).
            ``auto`` (default) picks ``bidirectional`` when most origins occur once
            and ``dijkstra`` otherwise. All-to-all tables use ``dijkstra`` (one search
            per source) or ``ch``: a contraction hierarchy of the graph, built on first
            use and kept with the adjacency matrix until the graph or weight changes,
            then one short upward search per origin and per destination joined through
            buckets. ``ch`` gives distances only (``output="distances"``) and no
            timetable; its costs match ``dijkstra`` up to float32 rounding. ``auto``
            uses an already built hierarchy for such tables.
        distance_format: ``"frame"`` (default) uses a pandas table. With
            ``output="distances"`` or ``"both"``, ``"dense"`` uses a NumPy array with
            ``np.inf`` for unreachable or out-of-cutoff pairs. ``"sparse"`` uses a SciPy
            CSR array for all-to-all mode. An absent entry means unreachable.
            Explicit zero costs are stored, so never call ``eliminate_zeros``.
            Use ``.tocoo()`` to get the ``row``, ``col`` and ``data`` arrays.
        departure_time: Leave the origins at this time of the service day (``"08:00"``, ``"25:10:00"``,
            a ``datetime.time`` or minutes after midnight) and follow ``urban_graph.timetable``: a travel edge
            is taken by the next trip, and costs are minutes after the departure. Needs ``weight="time_min"``,
            a directed graph with a timetable. None (default) uses the static weights.
        max_transfers: With ``departure_time`` or ``arrival_time``, the most transfers a route may make (None:
            any). With a departure time every unique origin runs its own search.
        min_transfer_min: Minimum transfer time as in :func:`single_source_dijkstra`.
        arrival_time: Arrive at the destinations by this time instead (same formats as ``departure_time``):
            every unique destination runs one search back along the timetable, and a cost is the minutes from
            the latest departure from the origin that still arrives in time to ``arrival_time``. All-to-all
            tables only.
        stat: Reduce a departure or arrival window as in :func:`single_source_dijkstra`.
        turn_cost: Price of one turn in the units of ``weight``: 30 with ``length_meter`` makes a turn as unwelcome
            as 30 more metres. Turns at nodes and bends inside an edge count alike, bends within 15 m, as at
            a crossing, count as one; costs and ``cutoff`` include them. None (default) makes turns free. Only for ``output="distances"``
            without a timetable, with ``method="auto"`` or ``"dijkstra"``.
        turn_angle: Smallest change of direction that counts as a turn, in degrees.

    Returns:
        A sparse DataFrame, ShortestPathResult or distance array. Array axes follow
        input order and preserve duplicate inputs. Pairwise dense output has one
        dimension with one value per input pair. With ``output="both"``, the paths
        remain a pandas table with the same labels and positions.
        Searches use the smaller unique input side when possible, stop once
        requested targets settle, and restore original directed route order.

    Examples:
        >>> import iduedu
        >>> walk = iduedu.load_example("walk")
        >>> buildings = iduedu.load_example("buildings")
        >>> homes = buildings.nlargest(2, "resident_number")
        >>> offices = buildings[buildings["resident_number"] == 0].head(3)
        >>> minutes = iduedu.od_matrix(walk, gdf_origins=homes, gdf_destinations=offices)
        >>> minutes.sparse.to_dense().astype(float).round(1)  # rows are homes, columns are offices
               0     1     14
        676  17.2  20.3  31.5
        156  21.8  26.8  38.0
    """
    window = clock_window(departure_time, arrival_time, stat, output=output)
    _validate_options(output, path_storage, max_workers, batch_size)
    _validate_distance_format(distance_format, output, one_dimensional="pairwise mode" if mode == "pairwise" else None)
    cutoff = _resolve_cutoff(cutoff, threshold)
    _check_od_method(mode, method)
    turns = check_turns(turn_cost, turn_angle, departure_time is not None or arrival_time is not None)
    origins, destinations = _resolve_od(
        urban_graph, origin_nodes, destination_nodes, gdf_origins, gdf_destinations, graph_node_column
    )
    return _od_resolved(
        urban_graph,
        origins,
        destinations,
        weight=weight,
        dtype=dtype,
        cutoff=cutoff,
        max_workers=max_workers,
        batch_size=batch_size,
        output=output,
        path_storage=path_storage,
        mode=mode,
        method=method,
        distance_format=distance_format,
        departure_time=departure_time,
        max_transfers=max_transfers,
        min_transfer_min=min_transfer_min,
        arrival_time=arrival_time,
        window=window,
        turns=turns,
    )


@renamed_parameters(origins_nodes="origin_nodes")
def iter_od_matrix(
    urban_graph: UrbanGraph,
    *,
    gdf_origins: pd.DataFrame | None = None,
    gdf_destinations: pd.DataFrame | None = None,
    origin_nodes: Iterable[Any] | None = None,
    destination_nodes: Iterable[Any] | None = None,
    graph_node_column: str = "graph_node_id",
    weight: Literal["length_meter", "time_min"] = "time_min",
    dtype: np.dtype = np.float32,
    threshold: float | None = None,
    max_workers: int | None = None,
    cutoff: float | None = None,
    output: Output = "distances",
    path_storage: PathStorage = "eager",
    mode: Literal["all_to_all", "pairwise"] = "all_to_all",
    batch_size: int = 256,
    method: Literal["auto", "bidirectional", "astar", "alt", "dijkstra", "ch"] = "auto",
    distance_format: DistanceFormat = "frame",
    departure_time: Any = None,
    max_transfers: int | None = None,
    min_transfer_min: float | None = None,
    arrival_time: Any = None,
    stat: WindowStat | None = None,
) -> Iterator[RoutingOutput]:
    """Yield OD results in origin-row blocks, using the same options as od_matrix.

    batch_size is the number of input origin rows per yielded block. In pairwise
    mode the corresponding destination rows are sliced too. Object-to-node
    matching is done once. Consume and release blocks to bound retained memory;
    collecting them all retains all tables/trees. Do not edit the graph while
    consuming an iterator. Validation occurs when iteration starts.

    Each block uses the selected ``distance_format``. With ``output="both"``, blocks
    are ShortestPathResult objects with distances in that format and pandas paths.
    Pairwise mode supports ``"frame"`` and ``"dense"``.
    Time windows and ``stat`` follow :func:`single_source_dijkstra` and apply to every block.

    Examples:
        >>> import iduedu
        >>> walk = iduedu.load_example("walk")
        >>> homes = walk.nearest_nodes(iduedu.load_example("buildings").nlargest(100, "resident_number"))
        >>> blocks = iduedu.iter_od_matrix(walk, origin_nodes=homes, destination_nodes=homes, batch_size=40)
        >>> for block in blocks:
        ...     print(f"{len(block)} origins, mean time {block.sparse.to_dense().to_numpy().mean():.1f} min")
        40 origins, mean time 14.2 min
        40 origins, mean time 13.5 min
        20 origins, mean time 13.2 min
    """
    window = clock_window(departure_time, arrival_time, stat, output=output)
    _validate_options(output, path_storage, max_workers, batch_size)
    _validate_distance_format(distance_format, output, one_dimensional="pairwise mode" if mode == "pairwise" else None)
    if batch_size is None:
        raise ValueError("iter_od_matrix requires a positive batch_size")
    cutoff = _resolve_cutoff(cutoff, threshold)
    origins, destinations = _resolve_od(
        urban_graph, origin_nodes, destination_nodes, gdf_origins, gdf_destinations, graph_node_column
    )
    if mode not in {"all_to_all", "pairwise"}:
        raise ValueError("mode must be 'all_to_all' or 'pairwise'")
    if mode == "pairwise" and len(origins) != len(destinations):
        raise ValueError("pairwise mode requires the same number of origins and destinations")
    _check_od_method(mode, method, output)
    if require_clock(departure_time, arrival_time, max_transfers, min_transfer_min):
        method = _clock_method(method)
    if mode == "pairwise" and method == "auto":
        method = _auto_pair_method(origins)
    for start in range(0, len(origins), batch_size):
        yield _od_resolved(
            urban_graph,
            origins.iloc[start : start + batch_size],
            destinations.iloc[start : start + batch_size] if mode == "pairwise" else destinations,
            weight=weight,
            dtype=dtype,
            cutoff=cutoff,
            max_workers=max_workers,
            batch_size=batch_size,
            output=output,
            path_storage=path_storage,
            mode=mode,
            method=method,
            distance_format=distance_format,
            departure_time=departure_time,
            max_transfers=max_transfers,
            min_transfer_min=min_transfer_min,
            arrival_time=arrival_time,
            window=window,
        )


def _auto_pair_method(origins):
    # Point-to-point searches pay off when origins rarely repeat; an origin with many destinations is
    # cheaper as one search that stops at all of them.
    return "bidirectional" if 2 * origins.nunique() > len(origins) else "dijkstra"


def _pair_route(urban_graph, source_node, target_node, *, weight, cutoff, method, turns=None):
    """Cost and node-id route of one pair by a point-to-point search: (inf, []) when not reached."""
    _check_pair_method(method)
    cutoff = _resolve_cutoff(cutoff)
    _prepare_graph(urban_graph, weight=weight, cutoff=cutoff, reverse=False)
    positions = _positions(urban_graph, [source_node, target_node])
    if turns is not None:
        graph = _turn_graph(urban_graph, weight, turns)
        costs, flat, offsets = graph.csr.shortest_pairs(
            graph.reverse, positions[:1], positions[1:] + graph.homes, _cutoff_float(cutoff), True, 1
        )
        flat, offsets = graph.routes(flat, offsets)
        if not np.isfinite(costs[0]):
            return float("inf"), []
        return float(costs[0]), _node_ids(urban_graph)[flat].tolist()
    costs, flat, offsets = _kernel_pairs(
        urban_graph,
        positions[:1],
        positions[1:],
        cutoff=cutoff,
        method=method,
        routes=True,
        max_workers=1,
    )
    if not np.isfinite(costs[0]):
        return float("inf"), []
    return float(costs[0]), _node_ids(urban_graph)[flat[offsets[0] : offsets[1]]].tolist()


def single_source_dijkstra_path(
    urban_graph: UrbanGraph,
    source_node: Any,
    target_node: Any,
    *,
    weight: Literal["length_meter", "time_min"] = "time_min",
    cutoff: float | None = None,
    reverse: bool = False,
) -> list[Any]:
    """Return one shortest node route, or [] when unreachable or beyond cutoff.

    With reverse on a directed graph the route runs from target_node to source_node
    along the edge directions. The search is bidirectional (see :func:`shortest_path`).

    Examples:
        >>> import iduedu
        >>> walk = iduedu.load_example("walk")
        >>> homes = iduedu.load_example("buildings").nlargest(2, "resident_number")
        >>> start, end = walk.nearest_nodes(homes)
        >>> path = iduedu.single_source_dijkstra_path(walk, start, end)
        >>> print(f"{len(path)} nodes from {path[0]} to {path[-1]}")
        23 nodes from 325 to 25
    """
    if reverse and urban_graph.is_directed:
        source_node, target_node = target_node, source_node
    return _pair_route(urban_graph, source_node, target_node, weight=weight, cutoff=cutoff, method="bidirectional")[1]


def multi_source_dijkstra_nearest_source(
    urban_graph: UrbanGraph,
    *,
    source_nodes: Iterable[Any] | None = None,
    gdf_sources: pd.DataFrame | None = None,
    graph_node_column: str = "graph_node_id",
    weight: Literal["length_meter", "time_min"] = "time_min",
    cutoff: float | None = None,
    reverse: bool = False,
    dtype: np.dtype = np.float32,
    departure_time: Any = None,
    max_transfers: int | None = None,
    min_transfer_min: float | None = None,
    arrival_time: Any = None,
    stat: WindowStat | None = None,
) -> pd.DataFrame:
    """Return nearest source_node and dist columns for each reachable node.

    This pandas table includes both source identifiers and costs. Use
    :func:`multi_source_dijkstra` with ``output="distances"`` and
    ``distance_format="dense"`` for an array of nearest-source costs.
    Time windows and ``stat`` follow :func:`single_source_dijkstra`. In a window, ``source_node`` is
    the most frequent nearest source across reachable samples, with ties broken in graph node order.

    Examples:
        >>> import iduedu
        >>> walk = iduedu.load_example("walk")
        >>> stops = walk.nodes_gdf.sample(3, random_state=1).index  # nodes of three places
        >>> nearest = iduedu.multi_source_dijkstra_nearest_source(walk, source_nodes=stops, cutoff=15)
        >>> nearest["source_node"].value_counts()  # how many nodes are nearest to every place
        source_node
        14673    3179
        2264     2950
        570      2435
        Name: count, dtype: int64
    """
    window = clock_window(departure_time, arrival_time, stat)
    sources = _sources(urban_graph, source_nodes, gdf_sources, graph_node_column)
    distances, owners = _series_search(
        urban_graph,
        sources,
        target_nodes=None,
        weight=weight,
        cutoff=cutoff,
        reverse=reverse,
        output="distances",
        path_storage="eager",
        dtype=dtype,
        distance_format="frame",
        nearest=True,
        departure_time=departure_time,
        max_transfers=max_transfers,
        min_transfer_min=min_transfer_min,
        arrival_time=arrival_time,
        window=window,
    )
    result = pd.concat([owners, distances], axis=1)
    result.attrs.update(distances.attrs)
    return result
