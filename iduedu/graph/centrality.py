"""Network centralities within travel-cost thresholds: reach, harmonic closeness, gravity and betweenness.

Every measure is local: it looks only at the nodes within a threshold along the network, and several
thresholds are computed from the same searches. On a graph that is cut at the border of a study area the
values near the border are biased (the network beyond it is missing); build the graph with a margin at least
as wide as the largest threshold and pass the study ``area``, so only the nodes inside are reported while
the searches use the whole graph.
"""

from typing import Any, Iterable, Literal

import geopandas as gpd
import numpy as np
import pandas as pd
import shapely
from scipy import sparse
from shapely.geometry.base import BaseGeometry

from iduedu.graph.graph_inputs import area_in_crs
from iduedu.graph.routing import _prepare_graph, _search_graph, _turn_graph
from iduedu.graph.timetable_routing import WindowStat, clock_window, reduce_clock, require_clock
from iduedu.graph.turns import check_spread, check_turns, felt_graphs
from iduedu.graph.urban_graph import UrbanGraph
from iduedu.graph.within import band_betas, band_label, cost_bands, sum_within, value_rows

MEASURES = ("reach", "harmonic", "gravity", "betweenness")
_DECAY_OF = {"reach": "flat", "harmonic": "inverse", "gravity": "exp"}


def _node_weights(urban_graph: UrbanGraph, node_weights) -> np.ndarray | None:
    """Weights in node order from a column name, a Series indexed by node id or an array."""
    if node_weights is None:
        return None
    nodes = urban_graph.nodes_gdf
    if isinstance(node_weights, str):
        if node_weights not in nodes.columns:
            raise KeyError(f"graph.nodes_gdf has no column {node_weights!r}")
        values = pd.to_numeric(nodes[node_weights], errors="coerce").to_numpy(dtype=float)
    elif isinstance(node_weights, pd.Series):
        values = pd.to_numeric(node_weights.reindex(nodes.index), errors="coerce").to_numpy(dtype=float)
    else:
        values = np.asarray(node_weights, dtype=float)
        if values.shape != (len(nodes),):
            raise ValueError("node_weights must hold one value per node")
    values = np.where(np.isfinite(values), values, 0.0)
    if (values < 0).any():
        raise ValueError("node_weights must be non-negative")
    return values


def _inside(urban_graph: UrbanGraph, area) -> np.ndarray:
    """Positions of the nodes inside ``area`` (all nodes without it)."""
    nodes = urban_graph.nodes_gdf
    if area is None:
        return np.arange(len(nodes))
    polygon = area_in_crs(area, nodes.crs or urban_graph.crs)
    shapely.prepare(polygon)
    return np.flatnonzero(shapely.intersects(polygon, nodes.geometry.values))


def _sample(n: int, sample, seed) -> tuple[np.ndarray, float]:
    """Source positions of a betweenness run and the factor that scales a sample to all sources."""
    if sample is None or sample >= n:
        return np.arange(n, dtype=np.int32), 1.0
    if isinstance(sample, bool) or not isinstance(sample, (int, np.integer)) or sample < 1:
        raise ValueError("sample must be a positive integer or None")
    picked = np.sort(np.random.default_rng(seed).choice(n, size=int(sample), replace=False))
    return picked.astype(np.int32), n / float(sample)


def centrality(  # pylint: disable=too-many-locals
    urban_graph: UrbanGraph,
    measures: Iterable[str] = ("reach", "harmonic", "gravity"),
    *,
    cutoffs: float | Iterable[float] | None = None,
    weight: Literal["length_meter", "time_min"] = "length_meter",
    beta: float | Iterable[float] | None = None,
    node_weights: str | pd.Series | np.ndarray | None = None,
    direction: Literal["from", "to"] = "from",
    area: BaseGeometry | gpd.GeoSeries | gpd.GeoDataFrame | None = None,
    sample: int | None = None,
    seed: int | None = 0,
    max_workers: int | None = None,
    departure_time: Any = None,
    arrival_time: Any = None,
    max_transfers: int | None = None,
    min_transfer_min: float | None = None,
    stat: WindowStat | None = None,
) -> pd.DataFrame:
    """Centralities of the nodes of a graph within travel-cost thresholds.

    For a node ``i``, the measures use the other nodes ``j`` within the cost threshold, their travel costs ``d``,
    and their weights ``w`` (1 without ``node_weights``):

    - ``reach``: ``Σ w``, how much is within the threshold;
    - ``harmonic``: ``Σ w / d``, closeness that favours near nodes (nodes at cost 0 are left out);
    - ``gravity``: ``Σ w · exp(-beta · d)``, weights scaled by exponential decay;
    - ``betweenness``: how many shortest paths no longer than the threshold pass through the node, each
      weighted by ``w`` of both of its ends. A path shared by several equally short routes is split between
      them, end points are not counted, and on undirected graphs every pair of nodes counts once.

    One cut-off search per reported node computes reach, harmonic closeness, and gravity. Betweenness requires a
    search from every graph node and takes much longer. Use ``sample`` to estimate it from randomly selected nodes.

    Args:
        urban_graph: Graph to measure.
        measures: Any of ``"reach"``, ``"harmonic"``, ``"gravity"``, ``"betweenness"``.
        cutoffs: Threshold or thresholds in the units of ``weight``; ``None`` for no limit.
        weight: Edge cost column: ``length_meter`` (metres, the default) or ``time_min`` (minutes).
        beta: Decay rate of ``gravity``, one value or one per threshold. By default ``4 / threshold``, which
            leaves a weight of 0.018 at the threshold; required when there is no threshold.
        node_weights: Weights of the nodes: a column of ``nodes_gdf``, a Series indexed by node id or an
            array in node order. Missing values count as 0.
        direction: On directed graphs, ``"from"`` measures the way from the node to the others, ``"to"``
            towards the node. Betweenness does not depend on it.
        area: Report only the nodes inside: a shapely geometry in EPSG:4326, as ``territory`` of the graph
            builders, or a GeoSeries / GeoDataFrame in any CRS. The searches still use the whole graph.
        sample: For betweenness, the number of randomly chosen source nodes; the result is scaled up to all
            nodes. ``None`` uses every node.
        seed: Seed of the sample.
        max_workers: Number of threads; ``None`` uses all cores.
        departure_time: Leave every reported node at this time of the service day and follow
            ``urban_graph.timetable`` (``direction="from"``, ``weight="time_min"``). Betweenness then counts
            the earliest-arrival paths of every source leaving at this time; trips equally early share the weight.
        arrival_time: Arrive at every reported node by this time instead (``direction="to"``; not for betweenness).
        stat: Reduce each measure over a timetable window as in :func:`single_source_dijkstra`.
        max_transfers: With a time, the most transfers between vehicles (None: any).
        min_transfer_min: Minimum transfer time as in :func:`iduedu.single_source_dijkstra`.

    Returns:
        DataFrame indexed by node id with one column per measure and threshold, named ``<measure>_<cutoff>``
        (``reach_400``, ``betweenness_inf``).

    Raises:
        ValueError: If a measure is unknown, or ``cutoffs``, ``beta`` or ``node_weights`` are invalid.

    Examples:
        >>> import iduedu
        >>> walk = iduedu.load_example("walk")
        >>> area = iduedu.load_example("buildings").head(20)
        >>> scores = iduedu.centrality(walk, ["reach", "harmonic"], cutoffs=400, area=area)
        >>> scores.max().round(1)
        reach_400       593.0
        harmonic_400      4.4
        dtype: float64
    """
    window = clock_window(departure_time, arrival_time, stat)
    measures = list(dict.fromkeys(measures))
    unknown = [m for m in measures if m not in MEASURES]
    if unknown or not measures:
        raise ValueError(f"measures must be chosen from {MEASURES}, got {unknown or measures}")
    if direction not in {"from", "to"}:
        raise ValueError("direction must be 'from' or 'to'")
    clock = None
    if require_clock(departure_time, arrival_time, max_transfers, min_transfer_min):
        if "betweenness" in measures and arrival_time is not None:
            raise ValueError("betweenness follows a timetable from departure_time; arrival_time is not supported")
        if (departure_time is not None and direction != "from") or (arrival_time is not None and direction != "to"):
            raise ValueError("use departure_time with direction='from' or arrival_time with direction='to'")
        clock = {
            "departure_time": departure_time,
            "arrival_time": arrival_time,
            "max_transfers": max_transfers,
            "min_transfer_min": min_transfer_min,
        }
    bands = cost_bands(cutoffs)
    weights = _node_weights(urban_graph, node_weights)
    _prepare_graph(urban_graph, weight=weight, cutoff=None, reverse=False)
    n = len(urban_graph.nodes_gdf)
    reported = _inside(urban_graph, area)
    out: dict[str, np.ndarray] = {}

    local = [m for m in measures if m != "betweenness"]
    if local:
        decays = [_DECAY_OF[m] for m in local]
        betas = band_betas(bands, decays, beta)
        carriers = np.arange(n) if weights is None else np.flatnonzero(weights > 0)
        amount = np.ones(len(carriers)) if weights is None else weights[carriers]
        values = value_rows(
            n,
            np.tile(carriers, len(local)),
            np.repeat(np.arange(len(local)), len(carriers)),
            np.tile(amount, len(local)),
            len(local),
        )
        sums = reduce_clock(
            sum_within,
            urban_graph,
            reported,
            values,
            len(local),
            bands,
            weight=weight,
            decay=decays,
            betas=betas,
            reverse=direction == "to",
            skip_source=True,
            max_workers=max_workers,
            clock=clock,
            window=window,
        )
        for c, measure in enumerate(local):
            for b, band in enumerate(bands):
                out[f"{measure}_{band_label(band)}"] = sums[:, b, c]

    if "betweenness" in measures:
        nodes_sum, _ = _betweenness(
            urban_graph, bands, weight, weights, sample, seed, False, max_workers, clock=clock, window=window
        )
        for b, band in enumerate(bands):
            out[f"betweenness_{band_label(band)}"] = nodes_sum[reported, b]

    columns = [f"{m}_{band_label(band)}" for m in measures for band in bands]
    return pd.DataFrame(out, index=urban_graph.nodes_gdf.index[reported].rename("node"))[columns]


def _betweenness(  # pylint: disable=too-many-arguments
    urban_graph,
    bands,
    weight,
    weights,
    sample,
    seed,
    edges,
    max_workers,
    *,
    clock=None,
    window=None,
    turns=None,
    spread=None,
):
    """Betweenness sums ``(nodes × bands, arcs × bands | None)`` in matrix order, scaled and halved as needed.

    With ``clock`` (the time keywords of :func:`_search_graph`) the paths follow the timetable; over a
    ``window`` the sums of every departure time are reduced by its statistic.
    """
    if spread is not None or turns is not None:
        return _felt_betweenness(
            urban_graph, bands, weight, weights, sample, seed, max_workers, turns=turns, spread=spread
        )
    csr = _prepare_graph(urban_graph, weight=weight, cutoff=None, reverse=False)
    sources, scale = _sample(csr.n_nodes, sample, seed)
    args = (
        sources,
        np.ascontiguousarray(bands, dtype=np.float32),
        None if weights is None else np.ascontiguousarray(weights, dtype=np.float32),
        edges,
        max_workers,
    )

    def run(times):
        graph = _search_graph(urban_graph, weight=weight, cutoff=None, reverse=False, **(clock | times))
        return graph.betweenness(*args)

    if clock is None:
        nodes_sum, arcs_sum = csr.betweenness(*args)
    elif window is None:
        nodes_sum, arcs_sum = run({})
    else:
        runs = [run(times) for times in window.options()]
        nodes_sum = window.reduce(nodes for nodes, _ in runs)
        arcs_sum = window.reduce(arcs for _, arcs in runs) if edges else None
    # An undirected graph holds both directions of every pair of nodes: count each pair once.
    scale = scale if urban_graph.is_directed else scale / 2.0
    return nodes_sum * scale, None if arcs_sum is None else arcs_sum * scale


def _felt_betweenness(  # pylint: disable=too-many-arguments,too-many-locals
    urban_graph, bands, weight, weights, sample, seed, max_workers, *, turns, spread
):
    """:func:`_betweenness` of the arcs with a price for turns and trips spread over near-shortest routes."""
    csr = _prepare_graph(urban_graph, weight=weight, cutoff=None, reverse=False)
    graph = None if turns is None else _turn_graph(urban_graph, weight, turns)
    if graph is not None:
        weights = graph.node_values(np.ones(csr.n_nodes) if weights is None else np.asarray(weights))
    values = None if weights is None else np.ascontiguousarray(weights, dtype=np.float32)
    total, runs = 0.0, 0
    for run, searched in enumerate(felt_graphs(urban_graph, weight, csr, graph, spread, seed)):
        # Every run takes its own sources: the mean then depends less on the sample.
        sources, scale = _sample(csr.n_nodes, sample, None if seed is None else seed + run)
        _, arcs = searched.betweenness(
            sources, np.ascontiguousarray(bands, dtype=np.float32), values, True, max_workers
        )
        total, runs = total + (arcs if graph is None else graph.on_arcs(arcs)) * scale, runs + 1
    return None, total / runs / (1.0 if urban_graph.is_directed else 2.0)


def _forward_clock(departure_time, arrival_time, max_transfers, min_transfer_min, stat, what):
    """Clock keywords and window of a search that leaves at ``departure_time`` (None: static)."""
    window = clock_window(departure_time, arrival_time, stat)
    if not require_clock(departure_time, arrival_time, max_transfers, min_transfer_min):
        return None, None
    if arrival_time is not None:
        raise ValueError(f"{what} follows a timetable from departure_time; arrival_time is not supported")
    clock = {"departure_time": departure_time, "max_transfers": max_transfers, "min_transfer_min": min_transfer_min}
    return clock, window


def edge_betweenness(  # pylint: disable=too-many-locals
    urban_graph: UrbanGraph,
    *,
    cutoffs: float | Iterable[float] | None = None,
    weight: Literal["length_meter", "time_min"] = "length_meter",
    node_weights: str | pd.Series | np.ndarray | None = None,
    sample: int | None = None,
    seed: int | None = 0,
    max_workers: int | None = None,
    departure_time: Any = None,
    max_transfers: int | None = None,
    min_transfer_min: float | None = None,
    stat: WindowStat | None = None,
    turn_cost: float | None = None,
    turn_angle: float = 45.0,
    route_spread: float | None = None,
    route_samples: int = 20,
) -> pd.DataFrame:
    """Betweenness of the edges of a graph: how many shortest paths within a threshold run along each edge.

    Paths are counted as in :func:`centrality`. The count for a two-way edge includes paths in both directions. Among
    parallel edges, paths count only towards the cheapest edge, with the count split among ties.

    Args:
        urban_graph: Graph to measure.
        cutoffs: Threshold or thresholds in the units of ``weight``; ``None`` for no limit.
        weight: Edge cost column: ``length_meter`` (metres, the default) or ``time_min`` (minutes).
        node_weights: Weights of the path ends, see :func:`centrality`.
        sample: Number of randomly chosen source nodes; the result is scaled up to all nodes.
        seed: Seed of the sample.
        max_workers: Number of threads; ``None`` uses all cores.
        departure_time: Leave every source at this time and follow ``urban_graph.timetable``
            (``weight="time_min"``), as in :func:`centrality`.
        max_transfers: With a time, the most transfers between vehicles (None: any).
        min_transfer_min: Minimum transfer time as in :func:`iduedu.single_source_dijkstra`.
        stat: Reduce the values over a departure window as in :func:`iduedu.single_source_dijkstra`.
        turn_cost: Price of one turn in the units of ``weight``: 30 with ``length_meter`` makes a turn as unwelcome
            as 30 more metres. Turns at nodes and bends inside an edge count alike, bends within 15 m, as at
            a crossing, count as one; costs and ``cutoff`` include them. None (default) makes turns free. Not with a timetable.
        turn_angle: Smallest change of direction that counts as a turn, in degrees.
        route_spread: Spread the trips over several near-shortest routes. People see a street of cost ``c`` as costing
            ``c`` give or take ``sqrt(route_spread * c)``: 10 with ``length_meter`` is 100 m for a walk of 1 km. The
            result is the mean of ``route_samples`` runs with such costs. None (default) uses the shortest paths.
        route_samples: Number of runs with ``route_spread``; the time grows with it.

    Returns:
        DataFrame indexed like ``edges_gdf`` with one column ``betweenness_<cutoff>`` per threshold.

    Examples:
        >>> import iduedu
        >>> walk = iduedu.load_example("walk")
        >>> scores = iduedu.edge_betweenness(walk, cutoffs=500)
        >>> busiest = scores["betweenness_500"].idxmax()
        >>> print(walk.edges_gdf.loc[busiest, "highway"], round(float(scores["betweenness_500"].max())))
        footway 62036
    """
    clock, window = _forward_clock(departure_time, None, max_transfers, min_transfer_min, stat, "betweenness")
    turns = check_turns(turn_cost, turn_angle, clock is not None)
    spread = check_spread(route_spread, route_samples, clock is not None)
    bands = cost_bands(cutoffs)
    weights = _node_weights(urban_graph, node_weights)
    _, arcs_sum = _betweenness(
        urban_graph,
        bands,
        weight,
        weights,
        sample,
        seed,
        True,
        max_workers,
        clock=clock,
        window=window,
        turns=turns,
        spread=spread,
    )
    forward, backward = arcs_to_edges(urban_graph, weight, arcs_sum)
    values = forward + backward
    edges = urban_graph.edges_gdf
    return pd.DataFrame(values, index=edges.index, columns=[f"betweenness_{band_label(band)}" for band in bands])


def arcs_to_edges(urban_graph: UrbanGraph, weight: str, arc_values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Values of the arcs of the routing matrix on the edges: ``(along u→v, along v→u)``, one row per edge.

    ``arc_values`` holds one value (or row of values) per arc of ``urban_graph.adjacency_matrix`` in CSR order,
    as the kernels return them after :func:`_prepare_graph` with the same ``weight``. An arc is realised by the
    cheapest edges between its nodes; equally cheap ones share its value. The reverse direction counts only for
    edges that can be travelled both ways.
    """
    arc_values = np.asarray(arc_values, dtype=float)
    matrix = urban_graph.adjacency_matrix
    edges = urban_graph.edges_gdf
    index = pd.Index(urban_graph.adjacency_nodelist)
    u, v = index.get_indexer(edges["u"]), index.get_indexer(edges["v"])
    cost = edges[weight].to_numpy(dtype=np.float32)

    direction = urban_graph.edge_direction_column
    if not urban_graph.is_directed:
        both = u != v
    elif direction is not None and direction in edges.columns:
        both = ~edges[direction].to_numpy(dtype=bool) & (u != v)
    else:
        both = np.zeros(len(edges), dtype=bool)

    # Position of the arc of each node pair in the matrix (-1 where the matrix has no such arc).
    arc_of = sparse.csr_matrix((np.arange(1, matrix.nnz + 1), matrix.indices, matrix.indptr), shape=matrix.shape)
    arc_cost = matrix.data.astype(np.float32)

    def realised(a, b, allowed):
        arc = np.asarray(arc_of[a, b]).ravel() - 1
        return arc, allowed & (arc >= 0) & (cost == arc_cost[np.maximum(arc, 0)])

    forward, forward_ok = realised(u, v, np.ones(len(edges), dtype=bool))
    backward, backward_ok = realised(v, u, both)
    sharing = np.bincount(forward[forward_ok], minlength=matrix.nnz) + np.bincount(
        backward[backward_ok], minlength=matrix.nnz
    )
    shape = (len(edges),) + arc_values.shape[1:]
    result = []
    for arc, ok in ((forward, forward_ok), (backward, backward_ok)):
        values = np.zeros(shape)
        share = sharing[arc[ok]].reshape((-1,) + (1,) * (arc_values.ndim - 1))
        values[ok] = arc_values[arc[ok]] / share
        result.append(values)
    return result[0], result[1]


__all__ = ["MEASURES", "centrality", "edge_betweenness"]
