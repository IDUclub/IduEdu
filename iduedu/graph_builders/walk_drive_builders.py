"""One graph of walking and driving: a walking layer and a driving layer joined where a car can be left."""

from typing import Literal

import geopandas as gpd
import numpy as np
import pandas as pd
import shapely
from shapely import MultiPolygon, Polygon

from iduedu import config
from iduedu.graph.layers import DRIVE_NODE_TYPE
from iduedu.graph.transformers import keep_largest_connected_component
from iduedu.graph.urban_graph import UrbanGraph
from iduedu.graph_builders.street_builders import get_street_graph, mode_graph

logger = config.logger

#: Nodes of the two layers are the same place when their coordinates agree to this many metres.
_SAME_PLACE_M = 0.01


def _shared_nodes(walk_nodes: gpd.GeoDataFrame, drive_nodes: gpd.GeoDataFrame) -> pd.DataFrame:
    """Pairs of positions (``walk``, ``drive``) of the nodes at the same coordinates."""

    def places(nodes: gpd.GeoDataFrame, name: str) -> pd.DataFrame:
        cells = np.round(shapely.get_coordinates(nodes.geometry.values) / _SAME_PLACE_M).astype(np.int64)
        table = pd.DataFrame({"x": cells[:, 0], "y": cells[:, 1], name: np.arange(len(nodes))})
        return table.drop_duplicates(["x", "y"])

    return places(walk_nodes, "walk").merge(places(drive_nodes, "drive"), on=["x", "y"])[["walk", "drive"]]


def _link_edges(tails, heads, points, kind: str, time_min: float, crs) -> gpd.GeoDataFrame:
    coordinates = np.repeat(shapely.get_coordinates(points), 2, axis=0)
    return gpd.GeoDataFrame(
        {
            "u": tails,
            "v": heads,
            "k": 0,
            "length_meter": 0.0,
            "time_min": float(time_min),
            "oneway": True,
            "type": kind,
        },
        geometry=shapely.linestrings(coordinates, indices=np.repeat(np.arange(len(points)), 2)),
        crs=crs,
    )


def join_walk_drive_graph(
    walk_g: UrbanGraph,
    drive_g: UrbanGraph,
    *,
    access_time_min: float = 1.0,
    parking_time_min: float = 2.0,
    keep_largest_subgraph: bool = True,
) -> UrbanGraph:
    """
    Join a walk graph and a drive graph into one graph where a trip can change between walking and driving.

    The two graphs stay separate layers. Wherever a node of one lies at the coordinates of a node of the other, a
    ``car_access`` edge leads from walking to driving and takes ``access_time_min``, and a ``parking`` edge leads
    back and takes ``parking_time_min``. A path through the graph therefore pays for every change, and a car never
    follows a footway. Take both layers from one street graph with ``simplify=False``, as
    :func:`get_walk_drive_graph` does: merging the edges of a mode removes nodes the layers share.

    Objects are matched to the walking layer only: :func:`nearest_nodes`, :func:`nearest_edges`,
    :func:`project_objects2urban_graph` and :func:`join_pt_walk_graph` leave out nodes of type ``"drive"``.

    Parameters:
        walk_g (UrbanGraph): Undirected walk graph.
        drive_g (UrbanGraph): Directed drive graph with an ``oneway`` column, in the same CRS.
        access_time_min (float): Minutes from walking to driving: reaching the car and setting off.
        parking_time_min (float): Minutes from driving to walking: finding a place and leaving the car.
        keep_largest_subgraph (bool): Keep only the largest strongly connected component.

    Returns:
        UrbanGraph: Directed multigraph of type ``"walk_drive"``. Walk nodes keep their ids; drive nodes get new
        ids and ``type`` ``"drive"``. The ``type`` of an edge is ``walk``, ``drive``, ``car_access`` or
        ``parking``; the last two have no length.

    Raises:
        ValueError: If the CRSs differ, ``walk_g`` is directed, ``drive_g`` has no ``oneway`` direction column, or
            a time is negative or not finite.

    Examples:
        >>> import iduedu
        >>> walk = iduedu.load_example("walk")
        >>> drive = iduedu.get_drive_graph(osm_id=1114252)
        >>> graph = iduedu.join_walk_drive_graph(walk, drive, parking_time_min=3)
        >>> graph.edges_gdf.loc[graph.edges_gdf["type"] == "parking", "time_min"].unique().tolist()
        [3.0]
    """
    if walk_g.crs != drive_g.crs:
        raise ValueError(f"CRS mismatch: walk_g.crs={walk_g.crs}, drive_g.crs={drive_g.crs}")
    for name, value in (("access_time_min", access_time_min), ("parking_time_min", parking_time_min)):
        if not np.isfinite(value) or value < 0:
            raise ValueError(f"{name} must be a non-negative number, got {value}")
    if walk_g.is_directed:
        raise ValueError("walk_g must be an undirected walk graph")
    if not drive_g.is_directed or drive_g.edge_direction_column != "oneway":
        raise ValueError("drive_g must be a directed graph with the direction column 'oneway'")

    walk_nodes = walk_g.nodes_gdf
    drive_nodes = drive_g.nodes_gdf.copy()
    first_id = int(walk_nodes.index.max()) + 1 if len(walk_nodes) else 0
    drive_ids = np.arange(first_id, first_id + len(drive_nodes), dtype=np.int64)
    walk_edges = walk_g.edges_gdf.assign(oneway=False, type="walk")
    drive_edges = drive_g.edges_gdf.assign(
        u=drive_ids[drive_nodes.index.get_indexer(drive_g.edges_gdf["u"])],
        v=drive_ids[drive_nodes.index.get_indexer(drive_g.edges_gdf["v"])],
        type=DRIVE_NODE_TYPE,
    )
    drive_nodes.index = pd.Index(drive_ids, name=walk_nodes.index.name)
    drive_nodes["type"] = DRIVE_NODE_TYPE

    shared = _shared_nodes(walk_nodes, drive_nodes)
    if shared.empty:
        logger.warning("The walk and drive graphs share no nodes: the layers stay unconnected")
    on_foot = walk_nodes.index.to_numpy()[shared["walk"]]
    in_car = drive_ids[shared["drive"]]
    points = walk_nodes.geometry.values[shared["walk"]]
    links = [
        _link_edges(on_foot, in_car, points, "car_access", access_time_min, walk_g.crs),
        _link_edges(in_car, on_foot, points, "parking", parking_time_min, walk_g.crs),
    ]

    node_parts = [part for part in (walk_nodes, drive_nodes) if len(part)]
    edge_parts = [part for part in (walk_edges, drive_edges, *links) if len(part)]
    if not edge_parts:
        return UrbanGraph.empty(
            crs=walk_g.crs,
            is_multigraph=True,
            is_directed=True,
            edge_direction_column="oneway",
            graph_type="walk_drive",
        )
    edges = pd.concat(edge_parts, ignore_index=True, sort=False)
    edges["k"] = edges.groupby(["u", "v"], sort=False).cumcount()
    graph = UrbanGraph(
        nodes_gdf=gpd.GeoDataFrame(pd.concat(node_parts, sort=False), crs=walk_g.crs),
        edges_gdf=gpd.GeoDataFrame(edges, crs=walk_g.crs),
        is_multigraph=True,
        is_directed=True,
        edge_direction_column="oneway",
        adjacency_weight=walk_g.adjacency_weight,
        crs=walk_g.crs,
        graph_type="walk_drive",
    )
    if keep_largest_subgraph:
        graph = keep_largest_connected_component(graph)
    return graph


def get_walk_drive_graph(
    *,
    osm_id: int | None = None,
    territory: Polygon | MultiPolygon | gpd.GeoDataFrame | None = None,
    access_time_min: float = 1.0,
    parking_time_min: float = 2.0,
    simplify: bool = True,
    keep_largest_subgraph: bool = True,
    clip_by_territory: bool = False,
    walk_speed: float = 5 * 1000 / 60,
    drive_network: Literal["drive", "drive_service"] = "drive",
    osm_edge_tags: list[str] | None = None,
) -> UrbanGraph:
    """
    Build one graph for trips that combine walking and driving.

    The streets are read once with :func:`get_street_graph` for walking and driving, and the graphs of the two
    modes are joined with :func:`join_walk_drive_graph`: a walking layer, a driving layer, and edges between them
    at the nodes they share, where a trip gets into the car or parks it.

    Parameters:
        osm_id (int | None): OSM relation id of the territory boundary. Provide this or ``territory``.
        territory: Boundary in EPSG:4326 or a GeoDataFrame, used when ``osm_id`` is not given.
        access_time_min (float): Minutes from walking to driving: reaching the car and setting off.
        parking_time_min (float): Minutes from driving to walking: finding a place and leaving the car.
        simplify (bool): Merge segments into edges that run from junction to junction of either mode.
        keep_largest_subgraph (bool): Keep only the largest strongly connected component.
        clip_by_territory (bool): Clip edges by the exact boundary.
        walk_speed (float): Walking speed in metres per minute.
        drive_network: ``"drive"``, or ``"drive_service"`` to drive on service roads too.
        osm_edge_tags (list[str] | None): OSM tags kept on the edges, as in :func:`get_street_graph`.

    Returns:
        UrbanGraph: Directed multigraph of type ``"walk_drive"``, see :func:`join_walk_drive_graph`.

    Examples:
        >>> import iduedu
        >>> graph = iduedu.get_walk_drive_graph(osm_id=1114252, parking_time_min=3)
        >>> sorted(graph.edges_gdf["type"].unique().tolist())
        ['car_access', 'drive', 'parking', 'walk']
    """
    street = get_street_graph(
        osm_id=osm_id,
        territory=territory,
        modes=("walk", "drive"),
        simplify=simplify,
        clip_by_territory=clip_by_territory,
        walk_speed=walk_speed,
        drive_network=drive_network,
        osm_edge_tags=osm_edge_tags,
    )
    if street.edges_gdf.empty:
        return UrbanGraph.empty(
            crs=street.crs,
            is_multigraph=True,
            is_directed=True,
            edge_direction_column="oneway",
            graph_type="walk_drive",
        )
    return join_walk_drive_graph(
        mode_graph(street, "walk", simplify=False),
        mode_graph(street, "drive", simplify=False),
        access_time_min=access_time_min,
        parking_time_min=parking_time_min,
        keep_largest_subgraph=keep_largest_subgraph,
    )
