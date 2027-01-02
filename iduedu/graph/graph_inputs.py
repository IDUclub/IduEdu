from typing import Any, Iterable

import geopandas as gpd
import numpy as np
import pandas as pd
import shapely
from pyproj import CRS
from shapely.geometry.base import BaseGeometry

from iduedu._renamed import renamed_parameters
from iduedu.graph.layers import edges_on_foot, nodes_on_foot
from iduedu.graph.urban_graph import UrbanGraph

#: CRS of bare shapely geometries passed as areas, as in the graph builders' ``territory``.
AREA_CRS = 4326


def geometries_in_crs(geometry, crs, name: str = "area") -> gpd.GeoSeries:
    """Area geometries as a GeoSeries in ``crs``.

    The rule of every function that takes an area or a clipping polygon, the same as for ``territory`` in the
    graph builders: a bare shapely geometry is in EPSG:4326 (longitude, latitude); a GeoSeries or GeoDataFrame
    carries its own CRS and is reprojected.
    """
    if isinstance(geometry, BaseGeometry):
        geometry = gpd.GeoSeries([geometry], crs=AREA_CRS)
    elif isinstance(geometry, gpd.GeoDataFrame):
        geometry = geometry.geometry
    if not isinstance(geometry, gpd.GeoSeries):
        raise TypeError(
            f"{name} must be a shapely geometry (EPSG:4326), GeoSeries or GeoDataFrame, got {type(geometry).__name__}"
        )
    if geometry.crs is None:
        raise ValueError(f"{name} has no CRS; set it, or pass a shapely geometry in EPSG:4326")
    if crs is not None and geometry.crs != crs:
        geometry = geometry.to_crs(crs)
    return geometry


def projected_crs(urban_graph: UrbanGraph, what: str, *, required: bool = False):
    """CRS of the graph (nodes, then edges, then the graph attribute), rejecting a geographic one.

    ``what`` names the caller in the error; ``required`` also rejects a graph without a CRS.
    """
    if not isinstance(urban_graph, UrbanGraph):
        raise TypeError(f"graph must be UrbanGraph, got {type(urban_graph).__name__}")
    crs = getattr(urban_graph.nodes_gdf, "crs", None) or getattr(urban_graph.edges_gdf, "crs", None) or urban_graph.crs
    if crs is None and required:
        raise ValueError(f"{what} needs a graph with a CRS")
    if crs is not None and CRS.from_user_input(crs).is_geographic:
        raise ValueError(f"{what} needs a projected CRS; reproject the graph first")
    return crs


def area_in_crs(geometry, crs, name: str = "area") -> BaseGeometry:
    """One area geometry in ``crs`` (see :func:`geometries_in_crs`); several geometries are merged."""
    return shapely.union_all(geometries_in_crs(geometry, crs, name).values)


def _object_points(urban_graph: UrbanGraph, gdf: gpd.GeoDataFrame, what: str) -> gpd.GeoSeries:
    """Object representative points in the graph CRS, after checking the input table."""
    if not isinstance(gdf, gpd.GeoDataFrame):
        raise TypeError(f"gdf_objects must be GeoDataFrame, got {type(gdf).__name__}")
    if gdf.empty:
        raise ValueError("gdf_objects must not be empty")
    if gdf.index.has_duplicates:
        raise ValueError("gdf_objects.index must be unique")
    if gdf.crs is None:
        raise ValueError(f"gdf_objects must have CRS to calculate {what}")
    local_crs = getattr(urban_graph.nodes_gdf, "crs", None)
    if local_crs is None:
        local_crs = getattr(urban_graph.edges_gdf, "crs", None)
    if local_crs is None:
        raise ValueError("UrbanGraph does not have CRS on nodes_gdf or edges_gdf")
    points_geom = gdf.geometry
    if points_geom.crs != local_crs:
        points_geom = points_geom.to_crs(local_crs)
    return points_geom.representative_point()


@renamed_parameters(gdf="gdf_objects")
def nearest_edges(
    urban_graph: UrbanGraph,
    gdf_objects: gpd.GeoDataFrame,
    *,
    max_dist: float | None = None,
) -> pd.DataFrame:
    """Return the nearest graph edge for each input geometry, with the distance and the position along it.

    Objects are matched by their ``representative_point()`` in the graph CRS, as in :func:`nearest_nodes`.
    This does not change the graph; use :func:`project_objects2urban_graph` to insert objects into it.

    Args:
        urban_graph: Graph whose ``edges_gdf`` contains line geometries.
        gdf_objects: GeoDataFrame with geometries to match to graph edges.
        max_dist: Optional search radius in graph CRS units; objects farther from every edge get missing
            values. ``None`` searches without a limit.

    Returns:
        DataFrame indexed like ``gdf_objects`` with columns ``edge`` (label of the edge in ``edges_gdf``), ``u``,
        ``v`` (and ``k`` for multigraphs), ``dist`` (distance from the object to the edge) and ``along``
        (distance from the start of the edge geometry to the closest point on it). When several edges are
        equally near, one of them is returned.

    Raises:
        TypeError: If ``gdf_objects`` is not a GeoDataFrame.
        ValueError: If the graph has no edges or geometries cannot be matched safely.

    See also:
        https://iduclub.github.io/IduEdu/examples/objects_and_nearest_nodes.html

    Examples:
        >>> import iduedu
        >>> walk = iduedu.load_example("walk")
        >>> homes = iduedu.load_example("buildings").head(3)
        >>> iduedu.nearest_edges(walk, homes).round(1)
           edge     u      v  k  dist  along
        0  1175   830  19639  0  12.8   12.1
        1  2996  2023   2000  0  39.5  133.4
        2  6177  4201  20224  0   9.5   20.7
    """
    edges_gdf = urban_graph.edges_gdf
    if not isinstance(edges_gdf, gpd.GeoDataFrame) or edges_gdf.empty:
        raise ValueError("graph has no edge geometries to match objects to")
    if max_dist is not None and (not np.isfinite(max_dist) or max_dist < 0):
        raise ValueError("max_dist must be a non-negative number or None")
    edges_gdf = edges_on_foot(urban_graph.nodes_gdf, edges_gdf)
    points_geom = _object_points(urban_graph, gdf_objects, "nearest graph edges")

    matches, distances = edges_gdf.sindex.nearest(
        points_geom.values, return_all=False, max_distance=max_dist, return_distance=True
    )
    object_pos, edge_pos = matches
    found = edges_gdf.iloc[edge_pos]

    def column(values):
        # Missing rows for objects beyond max_dist; integer ids stay integers (nullable).
        series = pd.Series(values, index=gdf_objects.index[object_pos]).reindex(gdf_objects.index)
        if pd.api.types.is_integer_dtype(np.asarray(values).dtype):
            series = series.astype("Int64")
        return series

    keys = ["u", "v"] + (["k"] if urban_graph.is_multigraph and "k" in edges_gdf.columns else [])
    result = pd.DataFrame({"edge": column(found.index.to_numpy())}, index=gdf_objects.index)
    for key in keys:
        result[key] = column(found[key].to_numpy())
    result["dist"] = column(np.asarray(distances, dtype=float))
    result["along"] = column(shapely.line_locate_point(found.geometry.values, points_geom.values[object_pos]))
    return result


@renamed_parameters(gdf="gdf_objects")
def nearest_nodes(
    urban_graph: UrbanGraph,
    gdf_objects: gpd.GeoDataFrame,
    *,
    graph_node_column: str = "graph_node_id",
) -> pd.Series:
    """Return the nearest graph node id for each input geometry.

    In a graph of :func:`get_walk_drive_graph` only walking nodes are matched: driving nodes lie at the same places.

    Args:
        urban_graph: Graph whose ``nodes_gdf`` contains point geometries.
        gdf_objects: GeoDataFrame with geometries to match to graph nodes.
        graph_node_column: Name assigned to the returned ``Series``.

    Returns:
        Series indexed like ``gdf_objects`` with nearest node ids as values.

    Raises:
        TypeError: If ``gdf_objects`` is not a GeoDataFrame.
        ValueError: If graph or object geometries cannot be matched safely.

    See also:
        https://iduclub.github.io/IduEdu/examples/objects_and_nearest_nodes.html

    Examples:
        >>> import iduedu
        >>> walk = iduedu.load_example("walk")
        >>> buildings = iduedu.load_example("buildings").head(3)
        >>> matches = iduedu.nearest_nodes(walk, buildings)
        >>> matches.tolist()
        [19639, 2000, 20224]
    """

    nodes_gdf = urban_graph.nodes_gdf
    if not isinstance(nodes_gdf, gpd.GeoDataFrame):
        raise TypeError("UrbanGraph nodes_gdf must be GeoDataFrame to calculate nearest graph nodes")
    if nodes_gdf.empty:
        raise ValueError("graph is empty")
    if nodes_gdf.index.has_duplicates:
        raise ValueError("graph.nodes_gdf.index must be unique")
    nodes_gdf = nodes_on_foot(nodes_gdf)
    points_geom = _object_points(urban_graph, gdf_objects, "nearest graph nodes")

    matches = nodes_gdf.sindex.nearest(points_geom.values, return_all=False)
    order = np.argsort(matches[0], kind="stable")
    nearest_positions = matches[1][order]
    if len(nearest_positions) != len(gdf_objects):
        raise ValueError("Could not find nearest graph node for some input geometries")

    node_ids = nodes_gdf.index.to_numpy()[nearest_positions]
    return pd.Series(node_ids, index=gdf_objects.index, name=graph_node_column)


def resolve_graph_nodes_input(
    *,
    urban_graph: UrbanGraph,
    nodes: Iterable[Any] | None,
    gdf: gpd.GeoDataFrame | pd.DataFrame | None,
    graph_node_column: str,
    nodes_name: str,
    gdf_name: str,
) -> pd.Series:
    """Normalize ``nodes`` or ``gdf`` inputs into graph node ids.

    If ``gdf`` already contains ``graph_node_column``, values are read from
    that column. Otherwise ``gdf`` must be a GeoDataFrame and each geometry is
    matched to the nearest graph node. Plain ``nodes`` input is validated and
    returned as a Series indexed by node ids.
    """

    if nodes is not None and gdf is not None:
        raise ValueError(f"Pass either {nodes_name} or {gdf_name}, not both")
    if nodes is None and gdf is None:
        raise ValueError(f"Pass {nodes_name} or {gdf_name}")

    if not isinstance(urban_graph, UrbanGraph):
        raise TypeError(f"graph must be UrbanGraph, got {type(urban_graph).__name__}")
    if len(urban_graph.nodes_gdf) == 0:
        raise ValueError("graph is empty")

    graph_node_index = urban_graph.nodes_gdf.index
    if graph_node_index.has_duplicates:
        raise ValueError("graph.nodes_gdf.index must be unique")

    if gdf is not None:
        if not isinstance(gdf, (gpd.GeoDataFrame, pd.DataFrame)):
            raise TypeError(f"{gdf_name} must be DataFrame or GeoDataFrame, got {type(gdf).__name__}")
        if gdf.empty:
            raise ValueError(f"{gdf_name} must not be empty")
        if gdf.index.has_duplicates:
            raise ValueError(f"{gdf_name}.index must be unique")
        if graph_node_column in gdf.columns:
            if gdf[graph_node_column].isna().any():
                raise ValueError(f"{gdf_name}[{graph_node_column!r}] contains NaN")
            result = gdf[graph_node_column].copy()
        else:
            if not isinstance(gdf, gpd.GeoDataFrame):
                raise KeyError(f"{gdf_name} has no node column {graph_node_column!r} and no geometry")
            result = nearest_nodes(urban_graph, gdf, graph_node_column=graph_node_column)
    else:
        # Keep integer arrays in their native representation for large OD inputs.
        resolved_nodes = nodes.copy() if _integer_node_array(nodes, graph_node_index) else list(nodes)
        if len(resolved_nodes) == 0:
            raise ValueError(f"{nodes_name} must not be empty")
        if pd.isna(pd.Series(resolved_nodes)).any():
            raise ValueError(f"{nodes_name} must not contain NaN")
        result = pd.Series(resolved_nodes, index=pd.Index(resolved_nodes), name=graph_node_column)

    values = result.to_numpy()
    if _integer_node_array(values, graph_node_index):
        missing_nodes = values[graph_node_index.get_indexer(values) < 0].tolist()
    else:
        missing_nodes = [node for node in values if node not in graph_node_index]
    if missing_nodes:
        preview = missing_nodes[:10]
        raise ValueError(
            f"{nodes_name} contain nodes that are absent in graph: {preview}"
            + (" ..." if len(missing_nodes) > 10 else "")
        )

    return result


def _integer_node_array(nodes, index):
    return isinstance(nodes, np.ndarray) and nodes.ndim == 1 and nodes.dtype.kind in "iu" and nodes.dtype == index.dtype


def _positions(graph, nodes):
    # _prepare_graph aligns adjacency positions with the node index.
    index = graph.nodes_gdf.index
    if _integer_node_array(nodes, index):
        positions = index.get_indexer(nodes)
        missing = nodes[positions < 0].tolist()
        if not missing:
            return positions.astype(np.int32, copy=False)
    else:
        nodes = list(nodes)
        position_of = graph.node_to_adjacency_pos
        missing = [node for node in nodes if node not in position_of]
        if not missing:
            return np.array([position_of[node] for node in nodes], dtype=np.int32)
    raise ValueError(f"Requested nodes are absent in graph: {missing[:10]}")


def _targets(graph, target_nodes):
    if target_nodes is None:
        return np.empty(0, dtype=np.int32), None
    nodes = list(target_nodes)
    if not nodes:
        raise ValueError("target_nodes must not be empty; use None for all reachable nodes")
    return _positions(graph, nodes), pd.Index(nodes, name="node")
