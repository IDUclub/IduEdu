"""How unpleasant streets are to walk: courtyards found from buildings and a cost column with street factors."""

from collections.abc import Mapping
from typing import Literal

import geopandas as gpd
import numpy as np
import pandas as pd
import shapely

from iduedu.graph.urban_graph import UrbanGraph

#: Streets of the city as opposed to paths, driveways and passages, by the OSM ``highway`` tag.
STREET_CLASSES = frozenset(
    f"{name}{link}"
    for name in ("motorway", "trunk", "primary", "secondary", "tertiary", "unclassified", "residential")
    for link in ("", "_link")
) | {"living_street", "pedestrian", "road"}
#: Metres between the places of an edge that are looked at.
_LOOK_STEP = 20.0


def _lines(table, crs, every=True):
    edges = table.edges_gdf if isinstance(table, UrbanGraph) else table
    if "highway" in edges:
        edges = edges[edges["highway"].isin(STREET_CLASSES)]
    elif not every:
        edges = edges.iloc[:0]
    return edges.geometry.to_crs(crs).to_numpy()


def find_courtyards(
    urban_graph: UrbanGraph,
    buildings: gpd.GeoDataFrame | gpd.GeoSeries,
    *,
    streets: UrbanGraph | gpd.GeoDataFrame | None = None,
    street_distance: float = 60.0,
    building_distance: float = 40.0,
) -> pd.Series:
    """Find the edges that run through courtyards: behind the buildings, out of sight of any street.

    OpenStreetMap uses ``footway`` for both courtyard paths and pavements. A place on an edge is
    taken for a courtyard when a building stands within ``building_distance`` and no street can be seen within
    ``street_distance``, that is, the straight line to the nearest street crosses a building or there is no such
    street. An edge qualifies when more than half of its sample points, spaced 20 m apart, qualify.

    Args:
        urban_graph: Walking graph in a metric CRS.
        buildings: Building footprints in any CRS.
        streets: More streets, as a drive graph or lines in any CRS; rows with a ``highway`` column are limited to
            street classes, from ``motorway`` to ``living_street`` and ``pedestrian``. The edges of ``urban_graph``
            of these classes always count. They leave out streets whose pavements are drawn separately: pass the
            drive graph of the same place.
        street_distance: How far a street may be, in metres.
        building_distance: How near a building must be, in metres. Paths in parks have none.

    Returns:
        Boolean Series indexed like ``edges_gdf``.

    Examples:
        >>> import iduedu
        >>> walk = iduedu.load_example("walk")
        >>> buildings = iduedu.load_example("buildings")
        >>> drive = iduedu.get_drive_graph(osm_id=1114252)
        >>> courtyards = iduedu.find_courtyards(walk, buildings, streets=drive)
        >>> round(float(walk.edges_gdf.loc[courtyards, "length_meter"].sum()) / 1000, 1)  # km in courtyards
        42.1
    """
    if street_distance <= 0 or building_distance <= 0:
        raise ValueError("street_distance and building_distance must be positive")
    edges = urban_graph.edges_gdf
    walls = buildings.geometry.to_crs(edges.crs)
    walls = walls[walls.geom_type.isin(["Polygon", "MultiPolygon"]) & ~walls.is_empty].to_numpy()
    ways = _lines(urban_graph, edges.crs, every=False)
    if streets is not None:
        ways = np.concatenate([ways, _lines(streets, edges.crs)])

    lines = edges.geometry.to_numpy()
    length = np.nan_to_num(shapely.length(lines))
    looks = np.maximum(np.ceil(length / _LOOK_STEP), 1).astype(np.int64)
    owner = np.repeat(np.arange(len(edges)), looks)
    number = np.arange(len(owner)) - np.repeat(np.cumsum(looks) - looks, looks)
    places = shapely.line_interpolate_point(lines[owner], (number + 0.5) / looks[owner], normalized=True)

    hidden = np.zeros(len(places), dtype=bool)
    if len(walls):
        wall_tree = shapely.STRtree(walls)
        hidden[wall_tree.query_nearest(places, max_distance=building_distance, all_matches=False)[0]] = True
        if len(ways):
            near = np.flatnonzero(hidden)
            place, way = shapely.STRtree(ways).query_nearest(
                places[near], max_distance=street_distance, all_matches=False
            )
            views = shapely.shortest_line(places[near[place]], ways[way])
            blocked = np.zeros(len(views), dtype=bool)
            # A passage under a building starts inside its footprint: it is hidden, unless the street is there too.
            blocked[wall_tree.query(views, predicate="intersects")[0]] = True
            hidden[near[place[~blocked]]] = False
    share = np.bincount(owner, weights=hidden, minlength=len(edges)) / looks
    return pd.Series(share > 0.5, index=edges.index, name="courtyard")


def add_felt_cost(
    urban_graph: UrbanGraph,
    factors: Mapping[str, float] | None = None,
    *,
    courtyards: pd.Series | None = None,
    courtyard_factor: float = 1.5,
    weight: Literal["length_meter", "time_min"] = "length_meter",
    column: str = "felt_cost",
) -> UrbanGraph:
    """Add an edge column with the cost of streets as people feel it, to route by with ``weight=column``.

    The cost is ``weight`` times the factor of the street class (the ``highway`` column), times ``courtyard_factor``
    in courtyards. The real ``length_meter`` and ``time_min`` stay as they are.

    Args:
        urban_graph: Graph to extend; it is not changed.
        factors: Factor of every ``highway`` value that differs from 1, for example
            ``{"steps": 2, "service": 1.2, "pedestrian": 0.9}``. None (default) leaves the classes alike.
        courtyards: Boolean Series indexed like ``edges_gdf``, see :func:`find_courtyards`.
        courtyard_factor: Factor of these edges.
        weight: Column to multiply.
        column: Name of the new column.

    Returns:
        A new graph with the column.

    Examples:
        >>> import iduedu
        >>> walk = iduedu.load_example("walk")
        >>> felt = iduedu.add_felt_cost(walk, {"steps": 2, "service": 1.2})
        >>> homes = iduedu.load_example("buildings").nlargest(2, "resident_number")
        >>> start, end = walk.nearest_nodes(homes)
        >>> _, path = iduedu.shortest_path(felt, start, end, weight="felt_cost")
        >>> round(float(felt.path_to_edges(path)["length_meter"].sum()))  # real metres of the walk
        1053
    """
    factors = dict(factors or {})
    for name, value in {**factors, "courtyard_factor": courtyard_factor}.items():
        if not np.isfinite(value) or value <= 0:
            raise ValueError(f"factor of {name!r} must be a positive number, got {value}")
    edges = urban_graph.edges_gdf.copy()
    if factors and "highway" not in edges:
        raise ValueError("factors need the 'highway' column of the edges")
    cost = edges[weight].to_numpy(dtype=np.float64)
    if factors:
        cost = cost * edges["highway"].map(factors).astype(float).fillna(1.0).to_numpy()
    if courtyards is not None:
        inside = courtyards.reindex(edges.index)
        if inside.isna().any():
            raise ValueError("courtyards must have a value for every edge")
        cost = np.where(inside.to_numpy(dtype=bool), cost * courtyard_factor, cost)
    edges[column] = cost
    result = urban_graph.copy()
    result.edges_gdf = edges
    return result
