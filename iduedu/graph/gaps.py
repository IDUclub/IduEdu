"""Gaps of a street network: places where it stops short of a street that a walker would simply reach."""

from collections.abc import Iterable

import geopandas as gpd
import numpy as np
import pandas as pd
import shapely
from shapely.geometry.base import BaseGeometry

from iduedu.graph.components import connected_components
from iduedu.graph.editors import apply_urban_graph_changes
from iduedu.graph.edits import GraphEdits, resolve_graph_edits
from iduedu.graph.graph_inputs import geometries_in_crs, projected_crs
from iduedu.graph.routing import od_matrix
from iduedu.graph.stats import streets_per_node
from iduedu.graph.urban_graph import UrbanGraph

_SNAP = 1.0  # a gap that ends this close to a node (in CRS units) ends in the node
_TOUCH = 1e-2  # closer than this is not a gap that a line can close
_FREE_ENDS = 0.05  # share of a gap at each end that may touch a barrier: a path ends at a wall or a gate
_LEVELS = ("bridge", "tunnel")
_COLUMNS = ["node", "edge", "gap_meter", "network_meter", "geometry"]


def find_network_gaps(
    graph: UrbanGraph,
    max_gap: float = 20.0,
    *,
    min_ratio: float = 3.0,
    min_saving: float = 60.0,
    barriers: BaseGeometry | gpd.GeoSeries | gpd.GeoDataFrame | None = None,
    dead_ends_only: bool = True,
    edge_types: Iterable[str] | None = None,
    max_workers: int | None = None,
) -> gpd.GeoDataFrame:
    """Find places where the network stops short of a nearby street that is far away along the network.

    Footpaths of OpenStreetMap often end a few metres before the next path or street, and routes then make a long
    detour or do not exist. From every dead end, and from every node that is cut off from the largest connected
    part, the nearest edge within ``max_gap`` is taken for which the way along the network is long: at least
    ``min_ratio`` times the straight distance and ``min_saving`` metres more, or no way at all. One-way
    restrictions are ignored.

    Check reported gaps before closing them. A fence, a wall, or a steep slope may explain the gap. Pass such
    obstacles as ``barriers``. A large ``max_gap`` also finds gaps across a street where a driveway ends at the
    kerb. To exclude these gaps, pass the carriageways as barriers. The search excludes edges tagged as bridges
    or tunnels as connection targets because they pass above or below the gap. Streets clipped at the territory
    boundary also appear as dead ends.

    Args:
        graph: Graph in a projected (metric) CRS with ``length_meter`` on the edges.
        max_gap: Longest gap, in metres.
        min_ratio: Least ratio of the distance along the network to the gap.
        min_saving: Least difference between the distance along the network and the gap, in metres.
        barriers: Obstacles that prevent passage, such as buildings, water, fences, and railways. A gap that
            crosses one is skipped, and the next nearest edge is tried. A bare Shapely geometry is in EPSG:4326.
        dead_ends_only: ``False`` starts from every node, which also finds long detours between streets that pass
            each other, for example between two sides of a road without a crossing.
        edge_types: Use only edges whose ``type`` is one of these, for example ``["walk"]`` in an intermodal graph.
        max_workers: Number of threads; ``None`` uses all cores.

    Returns:
        GeoDataFrame in the CRS of the graph, shortest gaps first, at most one row per start node. The columns are
        ``node`` (the start), ``edge`` (label of the edge in ``edges_gdf``), ``gap_meter``, ``network_meter`` (the
        distance along the network, ``inf`` without a way) and the straight line as ``geometry``.

    Raises:
        TypeError: If ``graph`` is not an ``UrbanGraph``.
        ValueError: If the CRS is missing or geographic, or a parameter is out of range.
        KeyError: If ``edge_types`` is given and the edges have no ``type`` column.

    See also:
        :func:`close_network_gaps` adds the found lines to the graph.

    Examples:
        >>> import iduedu
        >>> walk = iduedu.load_example("walk")
        >>> buildings = iduedu.load_example("buildings")
        >>> gaps = iduedu.find_network_gaps(walk, max_gap=10, barriers=buildings)
        >>> gaps.nlargest(3, "network_meter")[["node", "gap_meter", "network_meter"]].round(1)
              node  gap_meter  network_meter
        617  22023        9.9         2624.3
        17   21293        1.7         2400.6
        322  19442        7.0         1377.5
    """
    crs = projected_crs(graph, "find_network_gaps", required=True)
    for name, value, least in (("max_gap", max_gap, 0), ("min_ratio", min_ratio, 1), ("min_saving", min_saving, 0)):
        if not np.isfinite(value) or value < least or (name == "max_gap" and value == 0):
            raise ValueError(
                f"{name} must be a finite number {'above' if name == 'max_gap' else 'of at least'} {least}"
            )
    empty = gpd.GeoDataFrame({name: [] for name in _COLUMNS}, geometry="geometry", crs=crs)

    edges = graph.edges_gdf
    if edge_types is not None:
        if "type" not in edges.columns:
            raise KeyError("edge_types needs a 'type' column in edges_gdf")
        edge_types = list(edge_types)
        edges = edges[edges["type"].isin(edge_types)]
    if edges.empty:
        return empty
    network = _undirected(graph, edges, crs)
    pairs = _candidates(network, edges, _starts(graph, network, edge_types, dead_ends_only), max_gap)
    if barriers is not None and len(pairs):
        obstacles = geometries_in_crs(barriers, crs, "barriers")
        obstacles = obstacles[~(obstacles.isna() | obstacles.is_empty)].to_numpy()
        middle = _lines(pairs, _FREE_ENDS)
        blocked = shapely.STRtree(obstacles).query(middle, predicate="intersects")[0]
        pairs = pairs.drop(index=pairs.index[np.unique(blocked)])

    # the search stops where every gap up to max_gap would be a detour anyway
    enough = max(min_ratio * max_gap, max_gap + min_saving)
    distance = _along(network, pairs, enough, max_workers)
    pairs = pairs[(distance >= min_ratio * pairs["gap"]) & (distance >= pairs["gap"] + min_saving)]
    pairs = pairs.sort_values(["gap", "start", "edge"], kind="stable").drop_duplicates("start")
    # two dead ends that face each other find the same gap from both sides
    ends = np.round(pairs[["x", "y", "to_x", "to_y"]].to_numpy(), 2).reshape(-1, 2, 2)
    swap = (ends[:, 0, 0] > ends[:, 1, 0]) | ((ends[:, 0, 0] == ends[:, 1, 0]) & (ends[:, 0, 1] > ends[:, 1, 1]))
    ends[swap] = ends[swap][:, ::-1]
    pairs = pairs[~pd.DataFrame(ends.reshape(-1, 4)).duplicated().to_numpy()]
    if pairs.empty:
        return empty
    return gpd.GeoDataFrame(
        {
            "node": network.nodes_gdf.index[pairs["start"]],
            "edge": edges.index[pairs["edge"]],
            "gap_meter": pairs["gap"].to_numpy(),
            "network_meter": _along(network, pairs, None, max_workers),
        },
        geometry=_lines(pairs),
        crs=crs,
    )


def close_network_gaps(
    graph: UrbanGraph,
    gaps: gpd.GeoDataFrame,
    *,
    speed_kmh: float = 5.0,
) -> UrbanGraph:
    """Add the gaps found by :func:`find_network_gaps` to the graph as edges that can be travelled both ways.

    The target edge is split where the new edge meets it. Drop the rows of ``gaps`` that should stay open before the
    call.

    Args:
        graph: The graph the gaps were found in.
        gaps: Rows of the result of :func:`find_network_gaps`; the edges take the ``type`` of the edge they join.
        speed_kmh: Speed that gives ``time_min`` of the new edges, 5 km/h by default as in the walk graphs.

    Returns:
        New ``UrbanGraph``; the given one is not changed.

    Raises:
        TypeError: If ``gaps`` is not a GeoDataFrame.
        ValueError: If ``speed_kmh`` is not positive, or a gap does not fit the graph (changed after the search).

    Examples:
        >>> import iduedu
        >>> walk = iduedu.load_example("walk")
        >>> gaps = iduedu.find_network_gaps(walk, max_gap=10)
        >>> joined = iduedu.close_network_gaps(walk, gaps)
        >>> [int((iduedu.streets_per_node(graph) == 1).sum()) for graph in (walk, joined)]  # dead ends before and after
        [4878, 4096]
    """
    if not isinstance(gaps, gpd.GeoDataFrame):
        raise TypeError(f"gaps must be GeoDataFrame, got {type(gaps).__name__}")
    if gaps.empty:
        return graph.copy()
    lines = gpd.GeoDataFrame(geometry=gaps.geometry.to_numpy(), crs=gaps.crs)
    known = gaps["edge"].isin(graph.edges_gdf.index)
    if not known.all():
        raise ValueError(f"{int((~known).sum())} gaps end in edges that are absent in the graph")
    if "type" in graph.edges_gdf.columns:
        types = graph.edges_gdf["type"]
        lines["type"] = types[~types.index.duplicated()].loc[gaps["edge"]].to_numpy()
    changes, skipped = resolve_graph_edits(
        graph, GraphEdits(add=lines), tolerance=_TOUCH, speed_kmh=speed_kmh, crossings="ignore"
    )
    if len(skipped):
        raise ValueError(f"{len(skipped)} gaps do not fit the graph: {skipped['reason'].iloc[0]}")
    return apply_urban_graph_changes(graph, changes)


def _undirected(graph, edges, crs) -> UrbanGraph:
    """The used edges alone, open in both directions: a one-way street is no gap."""
    table = edges[["u", "v", "length_meter", "geometry"]].reset_index(drop=True)
    table["time_min"] = table["length_meter"]
    table["k"] = np.arange(len(table))
    nodes = graph.nodes_gdf[["geometry"]]
    if nodes.crs != crs:
        nodes = nodes.to_crs(crs)
    if table.crs != crs:
        table = table.to_crs(crs)
    return UrbanGraph(nodes_gdf=nodes, edges_gdf=table, is_multigraph=True, is_directed=False, crs=crs)


def _starts(graph, network, edge_types, dead_ends_only) -> np.ndarray:
    """Positions of the nodes the search starts from."""
    streets = streets_per_node(graph, edge_types=edge_types).to_numpy()
    if not dead_ends_only:
        return np.flatnonzero(streets > 0)
    apart = np.ones(len(streets), dtype=bool)
    largest = max(connected_components(network), key=len)
    apart[network.nodes_gdf.index.get_indexer(list(largest))] = False
    return np.flatnonzero((streets == 1) | (apart & (streets > 0)))


def _candidates(network, edges, starts, max_gap) -> pd.DataFrame:
    """Pairs of a start and an edge near it: the closest point of the edge, and its distance to the ends of the edge."""
    nodes, table = network.nodes_gdf, network.edges_gdf
    points, lines = nodes.geometry.to_numpy()[starts], table.geometry.to_numpy()
    row, edge = shapely.STRtree(lines).query(points, predicate="dwithin", distance=max_gap)
    u, v = nodes.index.get_indexer(table["u"]), nodes.index.get_indexer(table["v"])
    keep = (u[edge] != starts[row]) & (v[edge] != starts[row])
    for tag in _LEVELS:
        if tag in edges.columns:
            values = edges[tag].astype(object)
            keep &= (values.isna() | values.isin(["", "no"])).to_numpy(dtype=bool)[edge]
    row, edge = row[keep], edge[keep]

    length = shapely.length(lines[edge])
    along = shapely.line_locate_point(lines[edge], points[row])
    along = np.where(along <= _SNAP, 0.0, np.where(along >= length - _SNAP, length, along))
    xy, to = shapely.get_coordinates(points[row]), shapely.line_interpolate_point(lines[edge], along)
    to_xy = shapely.get_coordinates(to)
    share = np.divide(along, length, out=np.zeros_like(along), where=length > 0)
    cost = table["length_meter"].to_numpy(dtype=float)[edge]
    pairs = pd.DataFrame(
        {
            "start": starts[row],
            "edge": edge,
            "u": u[edge],
            "v": v[edge],
            "from_u": share * cost,
            "from_v": (1 - share) * cost,
            "x": xy[:, 0],
            "y": xy[:, 1],
            "to_x": to_xy[:, 0],
            "to_y": to_xy[:, 1],
            "gap": np.hypot(*(to_xy - xy).T),
        }
    )
    return pairs[(pairs["gap"] > _TOUCH) & (pairs["gap"] <= max_gap)].reset_index(drop=True)


def _along(network, pairs, cutoff, max_workers) -> np.ndarray:
    """Distance along the network from the start to the end of every pair; ``inf`` beyond ``cutoff``."""
    if pairs.empty:
        return np.empty(0)
    ids = network.nodes_gdf.index.to_numpy()
    start = ids[pairs["start"].to_numpy()]
    distance = od_matrix(
        network,
        origin_nodes=np.concatenate([start, start]),
        destination_nodes=ids[np.concatenate([pairs["u"], pairs["v"]])],
        weight="length_meter",
        cutoff=cutoff,
        mode="pairwise",
        distance_format="dense",
        max_workers=max_workers,
    ).reshape(2, -1)
    return np.minimum(distance[0] + pairs["from_u"].to_numpy(), distance[1] + pairs["from_v"].to_numpy())


def _lines(pairs, trim: float = 0.0) -> np.ndarray:
    """Straight lines of the pairs, optionally without a share of the length at each end."""
    start, end = pairs[["x", "y"]].to_numpy(), pairs[["to_x", "to_y"]].to_numpy()
    return shapely.linestrings(np.stack([start + trim * (end - start), end - trim * (end - start)], axis=1))
