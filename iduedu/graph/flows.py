"""Flow assignment along shortest-path forests: trips from sources spread over destinations by attraction and cost.

Every cluster of sources (for example the entrances of one block) sends its summed flow to the nodes it reaches
within ``cutoff``. A reached node takes a share proportional to its attraction times a decay of the travel cost;
the shares travel back along the shortest-path tree, so every edge carries the flow of all the trips that pass
it. The result is an all-or-nothing assignment per search: equilibrium methods (BPR, MSA) repeat it with edge
costs updated between runs.
"""

from typing import Any, Iterable, Literal

import numpy as np
import pandas as pd

from iduedu.graph.centrality import _forward_clock, _node_weights, arcs_to_edges
from iduedu.graph.graph_inputs import _positions
from iduedu.graph.routing import _prepare_graph, _search_graph, _turn_graph
from iduedu.graph.timetable_routing import WindowStat
from iduedu.graph.turns import check_spread, check_turns, felt_graphs
from iduedu.graph.urban_graph import UrbanGraph


def assign_flows(  # pylint: disable=too-many-locals
    urban_graph: UrbanGraph,
    *,
    source_nodes: Iterable,
    source_flows: Iterable[float],
    node_weights: str | pd.Series | np.ndarray,
    cluster_offsets: Iterable[int] | None = None,
    decay: Literal["gaussian", "exp", "flat"] = "gaussian",
    mean: float | None = None,
    std: float | None = None,
    beta: float | None = None,
    cutoff: float | None = None,
    min_flow: float = 0.0,
    weight: Literal["length_meter", "time_min"] = "time_min",
    per: Literal["edges", "arcs"] = "edges",
    max_workers: int | None = None,
    departure_time: Any = None,
    max_transfers: int | None = None,
    min_transfer_min: float | None = None,
    stat: WindowStat | None = None,
    turn_cost: float | None = None,
    turn_angle: float = 45.0,
    route_spread: float | None = None,
    route_samples: int = 20,
    seed: int | None = 0,
) -> pd.DataFrame | np.ndarray:
    """Assign flows from sources to attractive nodes along shortest paths and sum them on the edges.

    Sources are grouped into clusters by ``cluster_offsets`` (cluster ``c`` contains the sources
    ``cluster_offsets[c]:cluster_offsets[c + 1]``; by default every source is a cluster of its own). One search per
    cluster starts from all its sources and assigns each node to its nearest source (ties use the source that
    comes first in ``nodes_gdf``). Every reached node other than a source is a destination with the weight
    ``node_weights[node] * decay(cost)``:

    - ``"gaussian"``: ``exp(-0.5 * ((cost - mean) / std) ** 2)``, trips of a typical length ``mean``;
    - ``"exp"``: ``exp(-beta * cost)``;
    - ``"flat"``: 1.

    The summed flow of the cluster's sources is split between its destinations in proportion to these weights and
    carried back along the search tree. An arc keeps the flow of one cluster only when it exceeds ``min_flow``
    or when the arc leaves a source and the flow is positive; the kept flows of all clusters are summed.

    Args:
        urban_graph: Graph to load.
        source_nodes: Graph node ids of the sources, grouped by cluster.
        source_flows: Flow sent from every source (trips, vehicles), finite and non-negative.
        node_weights: Attraction of every node: a ``nodes_gdf`` column name, a Series indexed by node id or an array
            in ``nodes_gdf`` order. Missing values count as 0.
        cluster_offsets: ``n_clusters + 1`` ascending positions into ``source_nodes`` starting at 0 and ending at
            ``len(source_nodes)``; ``None`` makes every source a cluster.
        decay: Decay of the destination weight with the travel cost.
        mean: Typical trip cost for ``"gaussian"``, in the units of ``weight``.
        std: Spread of trip costs for ``"gaussian"``, positive.
        beta: Rate of ``"exp"``, per unit of ``weight``.
        cutoff: Largest travel cost of a trip, inclusive; ``None`` for no limit.
        min_flow: Flow of one cluster below which an arc that does not leave a source is ignored.
        weight: Edge cost column: ``time_min`` (minutes, the default) or ``length_meter`` (metres).
        per: ``"edges"`` (default) for a table of the edges; ``"arcs"`` for one value per arc of
            ``urban_graph.adjacency_matrix`` (aligned with its ``data``, after the call), where parallel edges are
            one arc.
        max_workers: Number of threads; ``None`` uses all cores.
        departure_time: Every cluster leaves at this time of the service day and its trips follow
            ``urban_graph.timetable`` along earliest-arrival forests (``weight="time_min"``); costs and ``cutoff``
            are minutes after departure. A window ``(start, end[, step])`` reduces the flows of every
            departure time by ``stat`` (the mean by default), as in :func:`iduedu.single_source_dijkstra`.
        max_transfers: With a time, the most transfers between vehicles (None: any).
        min_transfer_min: Minimum transfer time as in :func:`iduedu.single_source_dijkstra`.
        stat: Statistic of a departure window.
        turn_cost: Price of one turn in the units of ``weight``: 30 with ``length_meter`` makes a turn as unwelcome
            as 30 more metres. Turns at nodes and bends inside an edge count alike, bends within 15 m, as at
            a crossing, count as one; costs and ``cutoff`` include them. None (default) makes turns free. Not with a timetable.
        turn_angle: Smallest change of direction that counts as a turn, in degrees.
        route_spread: Spread the trips over several near-shortest routes. People see a street of cost ``c`` as costing
            ``c`` give or take ``sqrt(route_spread * c)``: 10 with ``length_meter`` is 100 m for a walk of 1 km. The
            result is the mean of ``route_samples`` runs with such costs. None (default) uses the shortest paths.
        route_samples: Number of runs with ``route_spread``; the time grows with it.
        seed: Seed of these runs.

    Returns:
        With ``per="arcs"``, a float64 array of the arc flows. Otherwise a DataFrame indexed like ``edges_gdf``
        with ``flow_uv`` (along the edge from ``u`` to ``v``), ``flow_vu`` (against it, for edges travelled both
        ways) and their sum ``flow``. Among parallel edges, flow is assigned only to the cheapest edge or split among
        ties.

    Examples:
        >>> import iduedu
        >>> walk = iduedu.load_example("walk")
        >>> homes = iduedu.load_example("buildings").query("resident_number > 0")
        >>> stops = walk.nodes_gdf.sample(50, random_state=1).index  # nodes of fifty stops
        >>> attraction = walk.nodes_gdf.index.isin(stops).astype(float)
        >>> flows = iduedu.assign_flows(
        ...     walk,
        ...     source_nodes=walk.nearest_nodes(homes),
        ...     source_flows=homes["resident_number"],
        ...     node_weights=attraction,
        ...     decay="exp",
        ...     beta=1 / 400,
        ...     cutoff=1500,
        ...     weight="length_meter",
        ... )
        >>> round(float(flows["flow"].max()))  # people on the busiest street
        3016
    """
    if per not in ("edges", "arcs"):
        raise ValueError(f"per must be 'edges' or 'arcs', got {per!r}")
    clock, window = _forward_clock(departure_time, None, max_transfers, min_transfer_min, stat, "assign_flows")
    turns = check_turns(turn_cost, turn_angle, clock is not None)
    spread = check_spread(route_spread, route_samples, clock is not None)
    csr = _prepare_graph(urban_graph, weight=weight, cutoff=cutoff, reverse=False)
    nodes = np.asarray(list(source_nodes) if not isinstance(source_nodes, np.ndarray) else source_nodes)
    sources = _positions(urban_graph, nodes) if len(nodes) else np.empty(0, dtype=np.int32)
    flows = np.ascontiguousarray(np.asarray(list(source_flows), dtype=np.float64))
    if flows.shape != (len(sources),):
        raise ValueError("source_flows must hold one value per source node")
    if cluster_offsets is None:
        offsets = np.arange(len(sources) + 1, dtype=np.int64)
    else:
        offsets = np.ascontiguousarray(np.asarray(list(cluster_offsets), dtype=np.int64))
    weights = _node_weights(urban_graph, node_weights)
    args = (
        np.ascontiguousarray(sources, dtype=np.int32),
        flows,
        offsets,
        np.ascontiguousarray(weights, dtype=np.float64),
        decay,
    )
    options = {
        "mean": None if mean is None else float(mean),
        "std": None if std is None else float(std),
        "beta": None if beta is None else float(beta),
        "cutoff": None if cutoff is None else float(cutoff),
        "min_flow": float(min_flow),
        "n_threads": max_workers,
    }

    def run(times):
        graph = _search_graph(urban_graph, weight=weight, cutoff=cutoff, reverse=False, **(clock | times))
        return graph.assign_flows(*args, **options)

    if turns is not None or spread is not None:
        graph = None if turns is None else _turn_graph(urban_graph, weight, turns)
        if graph is not None:
            args = (*args[:3], graph.destination_values(args[3]), decay)
            options["homes"] = graph.homes
        total, runs = 0.0, 0
        for searched in felt_graphs(urban_graph, weight, csr, graph, spread, seed):
            total, runs = total + searched.assign_flows(*args, **options), runs + 1
        arc_flows = (total if graph is None else graph.on_arcs(total)) / runs
    elif clock is None:
        arc_flows = csr.assign_flows(*args, **options)
    elif window is None:
        arc_flows = run({})
    else:
        arc_flows = window.reduce(run(times) for times in window.options())
    if per == "arcs":
        return arc_flows
    forward, backward = arcs_to_edges(urban_graph, weight, arc_flows)
    return pd.DataFrame(
        {"flow_uv": forward, "flow_vu": backward, "flow": forward + backward}, index=urban_graph.edges_gdf.index
    )


__all__ = ["assign_flows"]
