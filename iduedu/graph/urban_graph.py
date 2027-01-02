import os
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable, Iterable, Iterator, Literal

import geopandas as gpd
import numpy as np
import pandas as pd
from scipy import sparse
from shapely.geometry.base import BaseGeometry

from iduedu._renamed import renamed_parameters
from iduedu.graph.adjacency import build_adjacency_matrix
from iduedu.graph.routes import normalize_routes, used_routes
from iduedu.graph.routing_result import DistanceFormat, ShortestPathResult
from iduedu.graph.timetable import normalize_timetable, prune_timetable
from iduedu.graph.timetable_routing import WindowStat
from iduedu.graph.validation import sync_graph_crs, validate_graph

if TYPE_CHECKING:
    from iduedu.graph.steiner import Groups, SteinerTree


class UrbanGraph:
    """Tabular representation of an urban transport graph.

    ``UrbanGraph`` stores nodes and edges as pandas-compatible tables and
    builds SciPy CSR adjacency matrices for shortest-path and OD-matrix
    calculations. Spatial graphs use ``GeoDataFrame`` tables: nodes are points,
    edges are lines, and both tables share the graph CRS.

    Args:
        nodes_gdf: Node table. Its index is the node id and must be unique.
            Spatial graphs should use point geometries.
        edges_gdf: Edge table. Required columns are ``u``, ``v``,
            ``geometry``, ``length_meter`` and ``time_min``. Multigraphs also
            require ``k``. Edge endpoint columns reference ``nodes_gdf.index``.
        is_multigraph: Whether multiple edges may exist between the same node
            pair. If true, ``(u, v, k)`` uniquely identifies an edge.
        is_directed: Whether edge direction is respected by adjacency-based
            algorithms.
        edge_direction_column: Optional boolean edge column. ``True`` means
            movement is allowed only from ``u`` to ``v``; ``False`` means both
            directions are allowed.
        adjacency_weight: Default edge column used when building weighted
            adjacency matrices.
        crs: Optional graph CRS. If omitted, it is inferred from GeoDataFrames
            when possible.
        graph_type: Optional semantic graph type such as ``"drive"``,
            ``"walk"`` or ``"intermodal"``.
        routes: Optional table of public-transport routes, one row per route
            variant, indexed by ``route_key`` (see :mod:`iduedu.graph.routes`).
            Edges refer to it by their ``route_key`` column; rows no edge refers
            to are dropped, so clipping or cutting a graph drops the routes it
            loses. Street graphs have none (``None``).
        timetable: Optional table of trip arrivals and departures in minutes
            after midnight for one service day, keyed by ``pattern_id``,
            ``trip_id`` and ``stop_position``. Only patterns referenced by
            edges are retained.

    Raises:
        TypeError: If node or edge tables use unsupported types.
        ValueError: If graph table contracts are violated.

    See also:
        https://iduclub.github.io/IduEdu/examples/urban_graph_basics.html

    Examples:
        >>> import iduedu
        >>> import geopandas as gpd
        >>> from shapely.geometry import LineString, Point
        >>> points = [Point(0, 0), Point(400, 0), Point(400, 300)]
        >>> nodes = gpd.GeoDataFrame(geometry=points, index=[1, 2, 3], crs=32636)
        >>> lines = [LineString(points[:2]), LineString(points[1:])]
        >>> edges = gpd.GeoDataFrame({"u": [1, 2], "v": [2, 3]}, geometry=lines, crs=32636)
        >>> edges["length_meter"] = edges.length
        >>> edges["time_min"] = edges["length_meter"] / 80
        >>> graph = iduedu.UrbanGraph(nodes, edges, is_multigraph=False, is_directed=False)
        >>> graph.shortest_path(1, 3, weight="length_meter")
        (700.0, [1, 2, 3])
    """

    __slots__ = (
        "nodes_gdf",
        "edges_gdf",
        "crs",
        "type",
        "is_multigraph",
        "is_directed",
        "edge_direction_column",
        "adjacency_matrix",
        "adjacency_nodelist",
        "node_to_adjacency_pos",
        "adjacency_weight",
        "routes",
        "timetable",
        "_csr_cache",
    )

    nodes_gdf: gpd.GeoDataFrame | pd.DataFrame
    edges_gdf: gpd.GeoDataFrame | pd.DataFrame
    crs: Any | None
    type: str | None
    is_multigraph: bool
    is_directed: bool
    edge_direction_column: str | None
    adjacency_matrix: sparse.csr_matrix | None
    adjacency_nodelist: list
    node_to_adjacency_pos: dict
    adjacency_weight: str
    routes: pd.DataFrame | None
    timetable: pd.DataFrame | None
    _csr_cache: Any

    def __init__(
        self,
        nodes_gdf: gpd.GeoDataFrame | pd.DataFrame,
        edges_gdf: gpd.GeoDataFrame | pd.DataFrame,
        is_multigraph: bool,
        is_directed: bool,
        *,
        edge_direction_column: str | None = None,
        adjacency_weight: str = "time_min",
        crs: Any | None = None,
        graph_type: str | None = None,
        routes: pd.DataFrame | None = None,
        timetable: pd.DataFrame | None = None,
    ):
        """Initialize graph tables, topology flags and adjacency cache state."""

        self._init_tables(
            nodes_gdf,
            edges_gdf,
            is_multigraph,
            is_directed,
            edge_direction_column,
            adjacency_weight,
            crs,
            graph_type,
            routes,
            timetable,
        )
        self.validate()

    def _init_tables(
        self,
        nodes_gdf,
        edges_gdf,
        is_multigraph,
        is_directed,
        edge_direction_column,
        adjacency_weight,
        crs,
        graph_type,
        routes,
        timetable,
    ):
        self.nodes_gdf = nodes_gdf
        self.edges_gdf = edges_gdf
        self.crs = crs
        self.type = graph_type
        self.is_multigraph = is_multigraph
        self.edge_direction_column = edge_direction_column
        self.is_directed = is_directed or edge_direction_column is not None
        self.adjacency_matrix = None
        self.adjacency_nodelist = []
        self.node_to_adjacency_pos = {}
        self.adjacency_weight = adjacency_weight
        self._csr_cache = None
        self.routes = used_routes(normalize_routes(routes), edges_gdf)
        self.timetable = prune_timetable(normalize_timetable(timetable), edges_gdf)

    def _with_validated_tables(self, nodes_gdf, edges_gdf) -> "UrbanGraph":
        """Create a fresh graph from derived tables with known-valid schema and topology."""
        graph = UrbanGraph.__new__(UrbanGraph)
        UrbanGraph._init_tables(
            graph,
            nodes_gdf,
            edges_gdf,
            self.is_multigraph,
            self.is_directed,
            self.edge_direction_column,
            self.adjacency_weight,
            self.crs,
            self.type,
            self.routes,
            self.timetable,
        )
        sync_graph_crs(graph)
        return graph

    def __getstate__(self):
        # The Rust view of the adjacency matrix is rebuilt on demand and is not pickled.
        return {name: getattr(self, name) for name in self.__slots__ if name != "_csr_cache"}

    def __setstate__(self, state):
        self.routes = None  # graphs pickled before the routes table existed
        self.timetable = None  # graphs pickled before the timetable existed
        for name, value in state.items():
            setattr(self, name, value)
        self._csr_cache = None

    def __repr__(self) -> str:
        crs = self.crs
        if crs is not None:
            epsg = crs.to_epsg()
            crs_str = f"EPSG:{epsg}" if epsg is not None else crs.to_string()
        else:
            crs_str = None
        return (
            f"UrbanGraph(nodes={len(self.nodes_gdf)}, edges={len(self.edges_gdf)}, "
            f"is_multigraph={self.is_multigraph}, is_directed={self.is_directed}, "
            f"edge_direction_column={self.edge_direction_column!r}, crs={crs_str!r}, type={self.type!r}"
            + (f", routes={len(self.routes)}" if self.routes is not None else "")
            + (f", timetable={len(self.timetable)}" if self.timetable is not None else "")
            + ")"
        )

    @classmethod
    def empty(
        cls,
        *,
        crs: Any | None = None,
        is_multigraph: bool = True,
        is_directed: bool = False,
        edge_direction_column: str | None = None,
        adjacency_weight: str = "time_min",
        graph_type: str | None = None,
        routes: pd.DataFrame | None = None,
        timetable: pd.DataFrame | None = None,
    ) -> "UrbanGraph":
        """Create an empty graph with the requested topology metadata.

        Examples:
            >>> import iduedu
            >>> walk = iduedu.load_example("walk")
            >>> draft = iduedu.UrbanGraph.empty(crs=walk.crs)
            >>> len(draft.nodes_gdf), draft.crs.to_epsg()
            (0, 32636)
        """
        nodes_gdf = gpd.GeoDataFrame(geometry=gpd.GeoSeries([], crs=crs), crs=crs)
        edge_columns = ["u", "v", "geometry", "length_meter", "time_min"]
        if is_multigraph:
            edge_columns.insert(2, "k")
        if edge_direction_column is not None:
            edge_columns.append(edge_direction_column)
        edges_gdf = gpd.GeoDataFrame(columns=edge_columns, geometry="geometry", crs=crs)
        if edge_direction_column is not None:
            edges_gdf[edge_direction_column] = pd.Series(dtype=bool)
        return cls(
            nodes_gdf=nodes_gdf,
            edges_gdf=edges_gdf,
            is_multigraph=is_multigraph,
            is_directed=is_directed,
            edge_direction_column=edge_direction_column,
            adjacency_weight=adjacency_weight,
            crs=crs,
            graph_type=graph_type,
            routes=routes,
            timetable=timetable,
        )

    def _sync_crs(self) -> None:
        sync_graph_crs(self)

    def validate(self) -> None:
        """Validate node, edge, topology and CRS contracts of the graph.

        Raises:
            TypeError: If graph tables use unsupported types.
            ValueError: If graph table contracts are violated.

        Examples:
            >>> import iduedu
            >>> walk = iduedu.load_example("walk")
            >>> walk.validate()
            >>> len(walk.edges_gdf)
            28855
        """

        validate_graph(self)
        normalize_timetable(self.timetable)

    def copy(self) -> "UrbanGraph":
        """Return an independent copy of the graph and cached adjacency state.

        Examples:
            >>> import iduedu
            >>> walk = iduedu.load_example("walk")
            >>> scenario = walk.copy()
            >>> len(scenario.edges_gdf)
            28855
        """

        graph = UrbanGraph(
            nodes_gdf=self.nodes_gdf.copy(),
            edges_gdf=self.edges_gdf.copy(),
            is_multigraph=self.is_multigraph,
            is_directed=self.is_directed,
            edge_direction_column=self.edge_direction_column,
            adjacency_weight=self.adjacency_weight,
            crs=self.crs,
            graph_type=self.type,
            routes=None if self.routes is None else self.routes.copy(),
            timetable=self.timetable,
        )

        if self.adjacency_matrix is not None:
            graph.adjacency_matrix = self.adjacency_matrix.copy()
            graph.adjacency_nodelist = list(self.adjacency_nodelist)
            graph.node_to_adjacency_pos = dict(self.node_to_adjacency_pos)

        return graph

    def write(self, path: str | Path, *, include_adjacency: bool = False) -> Path:
        """Write the graph to an ``.urbangraph`` archive.

        Args:
            path: Destination path with the ``.urbangraph`` suffix.
            include_adjacency: Whether to persist the cached adjacency matrix.

        Returns:
            Path to the written archive.

        See also:
            https://iduclub.github.io/IduEdu/examples/urban_graph_basics.html

        Examples:
            >>> import iduedu
            >>> walk = iduedu.load_example("walk")
            >>> path = walk.write("walk.urbangraph")
            >>> path.name
            'walk.urbangraph'
        """

        from iduedu.graph.io import write_urban_graph

        return write_urban_graph(self, path, include_adjacency=include_adjacency)

    @classmethod
    def read(cls, path: str | Path, *, validate: bool = True) -> "UrbanGraph":
        """Read an ``UrbanGraph`` from an ``.urbangraph`` archive.

        Args:
            path: Source path with the ``.urbangraph`` suffix.
            validate: Whether to validate the graph after reading.

        Returns:
            Restored graph instance.

        See also:
            https://iduclub.github.io/IduEdu/examples/urban_graph_basics.html

        Examples:
            >>> import iduedu
            >>> walk = iduedu.load_example("walk")
            >>> path = walk.write("walk.urbangraph")
            >>> restored = iduedu.UrbanGraph.read(path)
            >>> len(restored.nodes_gdf)
            21995
        """

        from iduedu.graph.io import read_urban_graph

        return read_urban_graph(path, validate=validate)

    def _replace_state_from(self, other: "UrbanGraph") -> None:
        if not isinstance(other, UrbanGraph):
            raise TypeError(f"other must be UrbanGraph, got {type(other).__name__}")
        self.nodes_gdf = other.nodes_gdf
        self.edges_gdf = other.edges_gdf
        self.is_multigraph = other.is_multigraph
        self.is_directed = other.is_directed
        self.edge_direction_column = other.edge_direction_column
        self.crs = other.crs
        self.type = other.type
        self.routes = other.routes
        self.timetable = other.timetable
        self.validate()
        self._sync_crs()
        self.adjacency_matrix = None
        self.adjacency_nodelist = []
        self.node_to_adjacency_pos = {}

    def _build_adjacency_matrix(
        self, *, nodelist: Iterable[Any], weight: str, multigraph_rule: Literal["min", "max"] = "min"
    ) -> sparse.csr_matrix:
        return build_adjacency_matrix(self, nodelist=nodelist, weight=weight, multigraph_rule=multigraph_rule)

    def update_adjacency_matrix(
        self,
        *,
        nodelist: Iterable[Any] | None = None,
        weight: str | None = None,
        multigraph_rule: Literal["min", "max"] = "min",
    ) -> sparse.csr_matrix:
        """Rebuild and store the graph adjacency matrix.

        Args:
            nodelist: Node ids to include in matrix order. If omitted, all
                graph nodes are used.
            weight: Edge weight column. If omitted, ``adjacency_weight`` is
                used.
            multigraph_rule: Aggregation rule for parallel edges.

        Returns:
            Built SciPy CSR adjacency matrix.

        Raises:
            KeyError: If ``weight`` is not present in ``edges_gdf``.
            ValueError: If edge weights are invalid.

        Examples:
            >>> import iduedu
            >>> walk = iduedu.load_example("walk")
            >>> matrix = walk.update_adjacency_matrix(weight="length_meter")
            >>> matrix.shape
            (21995, 21995)
        """

        if nodelist is None:
            nodelist = self.nodes_gdf.index.to_list()
        else:
            nodelist = list(nodelist)

        if weight is None:
            weight = self.adjacency_weight

        self.adjacency_matrix = self._build_adjacency_matrix(
            nodelist=nodelist, weight=weight, multigraph_rule=multigraph_rule
        )
        self.adjacency_nodelist = nodelist
        self.node_to_adjacency_pos = {node: i for i, node in enumerate(nodelist)}
        self.adjacency_weight = weight

        return self.adjacency_matrix

    def to_csr(
        self,
        *,
        nodelist: Iterable[Any] | None = None,
        weight: str | None = None,
        multigraph_rule: Literal["min", "max"] = "min",
    ) -> sparse.csr_matrix:
        """Build a CSR adjacency matrix without changing graph state.

        Args:
            nodelist: Node ids to include in matrix order. If omitted, all
                graph nodes are used.
            weight: Edge weight column. If omitted, ``adjacency_weight`` is
                used.
            multigraph_rule: Aggregation rule for parallel edges.

        Returns:
            Built SciPy CSR adjacency matrix.

        Examples:
            >>> import iduedu
            >>> walk = iduedu.load_example("walk")
            >>> matrix = walk.to_csr(weight="length_meter")
            >>> matrix.shape
            (21995, 21995)
        """

        if nodelist is None:
            nodelist = self.nodes_gdf.index.to_list()
        else:
            nodelist = list(nodelist)

        if weight is None:
            weight = self.adjacency_weight

        return self._build_adjacency_matrix(nodelist=nodelist, weight=weight, multigraph_rule=multigraph_rule)

    def connected_components(self) -> list[set[Any]]:
        """Return connected components for an undirected graph.

        See also:
            https://iduclub.github.io/IduEdu/examples/connectivity.html

        Examples:
            >>> import iduedu
            >>> walk = iduedu.load_example("walk")
            >>> local = walk.clip(iduedu.load_example("buildings").head(1).to_crs(walk.crs).buffer(400))
            >>> parts = local.connected_components()
            >>> [len(part) for part in parts][:4]
            [159, 3, 3, 1]
        """

        from iduedu.graph.components import connected_components

        return connected_components(self)

    def weakly_connected_components(self) -> list[set[Any]]:
        """Return weakly connected components, ignoring edge direction.

        See also:
            https://iduclub.github.io/IduEdu/examples/connectivity.html

        Examples:
            >>> import iduedu
            >>> drive = iduedu.get_drive_graph(osm_id=1114252, keep_largest_subgraph=False)
            >>> [len(part) for part in drive.weakly_connected_components()]
            [955]
        """

        from iduedu.graph.components import weakly_connected_components

        return weakly_connected_components(self)

    def strongly_connected_components(self) -> list[set[Any]]:
        """Return strongly connected components.

        See also:
            https://iduclub.github.io/IduEdu/examples/connectivity.html

        Examples:
            >>> import iduedu
            >>> drive = iduedu.get_drive_graph(osm_id=1114252, keep_largest_subgraph=False)
            >>> parts = drive.strongly_connected_components()
            >>> [len(part) for part in parts][:4]  # one-way streets at the border cut off single nodes
            [895, 1, 1, 1]
        """

        from iduedu.graph.components import strongly_connected_components

        return strongly_connected_components(self)

    def largest_component(self, *, mode: Literal["auto", "connected", "weak", "strong"] = "auto") -> set[Any]:
        """Return the largest component according to the selected mode.

        See also:
            https://iduclub.github.io/IduEdu/examples/connectivity.html

        Examples:
            >>> import iduedu
            >>> drive = iduedu.get_drive_graph(osm_id=1114252, keep_largest_subgraph=False)
            >>> [len(drive.largest_component(mode=mode)) for mode in ("weak", "strong")]
            [955, 895]
        """

        from iduedu.graph.components import largest_component

        return largest_component(self, mode=mode)

    def subgraph_by_nodes(self, nodes: Iterable[Any]) -> "UrbanGraph":
        """Return the node-induced subgraph for ``nodes``.

        See also:
            https://iduclub.github.io/IduEdu/examples/graph_operations.html

        Examples:
            >>> import iduedu
            >>> walk = iduedu.load_example("walk")
            >>> nodes = walk.edges_gdf[["u", "v"]].head(3).to_numpy().ravel()
            >>> local = walk.subgraph_by_nodes(nodes)
            >>> len(local.nodes_gdf), len(local.edges_gdf)
            (5, 3)
        """

        from iduedu.graph.editors import subgraph_by_nodes

        return subgraph_by_nodes(self, nodes)

    def route_edges(self, route_key: str) -> gpd.GeoDataFrame:
        """Travel edges of one route in the order of travel. See :func:`iduedu.route_edges`.

        Examples:
            >>> import iduedu
            >>> graph = iduedu.load_example("graph")
            >>> key = graph.routes.index[graph.routes["mode"] == "tram"][0]
            >>> edges = graph.route_edges(key)
            >>> print(f"{edges['length_meter'].sum() / 1000:.1f} km, {edges['time_min'].sum():.0f} min on board")
            6.3 km, 25 min on board
        """

        from iduedu.graph.routes import route_edges

        return route_edges(self, route_key)

    def route_stops(self, route_key: str) -> gpd.GeoDataFrame:
        """Stop nodes of one route in calling order. See :func:`iduedu.route_stops`.

        Examples:
            >>> import iduedu
            >>> graph = iduedu.load_example("graph")
            >>> key = graph.routes.index[graph.routes["mode"] == "tram"][0]
            >>> stops = graph.route_stops(key)
            >>> stops[["route", "position"]].head(3).reset_index(drop=True)
              route  position
            0     6         0
            1     6         1
            2     6         2
        """

        from iduedu.graph.routes import route_stops

        return route_stops(self, route_key)

    def routes_in_area(self, area) -> pd.DataFrame:
        """Routes with an edge or a stop in an area. See :func:`iduedu.routes_in_area`.

        Examples:
            >>> import iduedu
            >>> graph = iduedu.load_example("graph")
            >>> house = iduedu.load_example("buildings").nlargest(1, "resident_number").to_crs(graph.crs)
            >>> routes = graph.routes_in_area(house.buffer(300))
            >>> routes.groupby("mode")["ref"].nunique()
            mode
            bus           6
            tram          2
            trolleybus    2
            Name: ref, dtype: int64
        """

        from iduedu.graph.routes import routes_in_area

        return routes_in_area(self, area)

    def keep_largest_connected_component(
        self,
        *,
        mode: Literal["auto", "connected", "weak", "strong"] = "auto",
        inplace: bool = False,
    ) -> "UrbanGraph":
        """Keep only the largest graph component.

        See also:
            https://iduclub.github.io/IduEdu/examples/connectivity.html

        Examples:
            >>> import iduedu
            >>> drive = iduedu.get_drive_graph(osm_id=1114252, keep_largest_subgraph=False)
            >>> main = drive.keep_largest_connected_component()
            >>> print(len(drive.nodes_gdf), "nodes before,", len(main.nodes_gdf), "after")
            955 nodes before, 895 after
        """

        from iduedu.graph.transformers import keep_largest_connected_component

        filtered = keep_largest_connected_component(self, mode=mode)

        if not inplace:
            return filtered

        self._replace_state_from(filtered)
        return self

    def single_source_dijkstra(
        self,
        source_node: Any,
        *,
        target_nodes: Iterable[Any] | None = None,
        weight: Literal["length_meter", "time_min"] = "time_min",
        cutoff: float | None = None,
        reverse: bool = False,
        output: Literal["distances", "paths", "both"] = "both",
        path_storage: Literal["eager", "lazy"] = "eager",
        dtype: np.dtype = np.float32,
        distance_format: DistanceFormat = "frame",
        departure_time: Any = None,
        max_transfers: int | None = None,
        min_transfer_min: float | None = None,
        arrival_time: Any = None,
        stat: WindowStat | None = None,
    ) -> pd.Series | ShortestPathResult | np.ndarray:
        """Search once for distances and/or routes. See :func:`iduedu.single_source_dijkstra`.

        Time windows and stat follow :func:`iduedu.single_source_dijkstra`.

        Examples:
            >>> import iduedu
            >>> walk = iduedu.load_example("walk")
            >>> homes = iduedu.load_example("buildings").nlargest(1, "resident_number")
            >>> start = walk.nearest_nodes(homes).iloc[0]
            >>> minutes = walk.single_source_dijkstra(start, output="distances", cutoff=10)
            >>> print(f"{len(minutes)} nodes within {minutes.max():.0f} minutes of the house")
            1018 nodes within 10 minutes of the house
        """
        from iduedu.graph.routing import single_source_dijkstra

        return single_source_dijkstra(
            self,
            source_node,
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
            stat=stat,
        )

    def multi_source_dijkstra(
        self,
        *,
        source_nodes: Iterable[Any] | None = None,
        gdf_sources: pd.DataFrame | None = None,
        graph_node_column: str = "graph_node_id",
        target_nodes: Iterable[Any] | None = None,
        weight: Literal["length_meter", "time_min"] = "time_min",
        cutoff: float | None = None,
        reverse: bool = False,
        output: Literal["distances", "paths", "both"] = "both",
        path_storage: Literal["eager", "lazy"] = "eager",
        dtype: np.dtype = np.float32,
        distance_format: DistanceFormat = "frame",
        departure_time: Any = None,
        max_transfers: int | None = None,
        min_transfer_min: float | None = None,
        arrival_time: Any = None,
        stat: WindowStat | None = None,
    ) -> pd.Series | ShortestPathResult | np.ndarray:
        """Search from the nearest source. See :func:`iduedu.multi_source_dijkstra`.

        Time windows and stat follow :func:`iduedu.single_source_dijkstra`.

        Examples:
            >>> import iduedu
            >>> walk = iduedu.load_example("walk")
            >>> stops = walk.nodes_gdf.sample(20, random_state=1).index  # nodes of twenty places
            >>> minutes = walk.multi_source_dijkstra(source_nodes=stops, output="distances", cutoff=5)
            >>> print(f"{len(minutes) / len(walk.nodes_gdf):.0%} of the nodes are within 5 minutes of the nearest place")
            27% of the nodes are within 5 minutes of the nearest place
        """
        from iduedu.graph.routing import multi_source_dijkstra

        return multi_source_dijkstra(
            self,
            source_nodes=source_nodes,
            gdf_sources=gdf_sources,
            graph_node_column=graph_node_column,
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
            stat=stat,
        )

    def dijkstra_parallel(
        self,
        *,
        source_nodes: Iterable[Any] | None = None,
        gdf_sources: pd.DataFrame | None = None,
        graph_node_column: str = "graph_node_id",
        target_nodes: Iterable[Any] | None = None,
        weight: Literal["length_meter", "time_min"] = "time_min",
        cutoff: float | None = None,
        reverse: bool = False,
        output: Literal["distances", "paths", "both"] = "both",
        path_storage: Literal["eager", "lazy"] = "eager",
        dtype: np.dtype = np.float32,
        max_workers: int | None = None,
        batch_size: int | None = None,
        distance_format: DistanceFormat = "frame",
        departure_time: Any = None,
        max_transfers: int | None = None,
        min_transfer_min: float | None = None,
        arrival_time: Any = None,
        stat: WindowStat | None = None,
    ) -> pd.DataFrame | ShortestPathResult | np.ndarray | sparse.csr_array:
        """Run independent source searches. See :func:`iduedu.dijkstra_parallel`.

        Time windows and stat follow :func:`iduedu.single_source_dijkstra`.

        Examples:
            >>> import iduedu
            >>> walk = iduedu.load_example("walk")
            >>> buildings = iduedu.load_example("buildings")
            >>> homes = walk.nearest_nodes(buildings.nlargest(3, "resident_number"))
            >>> minutes = walk.dijkstra_parallel(source_nodes=homes, output="distances", cutoff=10)
            >>> (minutes.sparse.to_dense() <= 10).sum(axis=1).tolist()  # nodes within 10 minutes of every house
            [1018, 211, 1527]
        """
        from iduedu.graph.routing import dijkstra_parallel

        return dijkstra_parallel(
            self,
            source_nodes=source_nodes,
            gdf_sources=gdf_sources,
            graph_node_column=graph_node_column,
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
            stat=stat,
        )

    def single_source_dijkstra_path(
        self,
        source_node: Any,
        target_node: Any,
        *,
        weight: Literal["length_meter", "time_min"] = "time_min",
        cutoff: float | None = None,
        reverse: bool = False,
    ) -> list[Any]:
        """Return one shortest path as an ordered list of graph node ids.

        Examples:
            >>> import iduedu
            >>> walk = iduedu.load_example("walk")
            >>> homes = iduedu.load_example("buildings").nlargest(2, "resident_number")
            >>> start, end = walk.nearest_nodes(homes)
            >>> path = walk.single_source_dijkstra_path(start, end)
            >>> print(f"{len(path)} nodes from {path[0]} to {path[-1]}")
            23 nodes from 325 to 25
        """

        from iduedu.graph.shortest_paths import single_source_dijkstra_path

        return single_source_dijkstra_path(
            self,
            source_node,
            target_node,
            weight=weight,
            cutoff=cutoff,
            reverse=reverse,
        )

    def shortest_path(
        self,
        source_node: Any,
        target_node: Any,
        *,
        weight: Literal["length_meter", "time_min"] = "time_min",
        cutoff: float | None = None,
        method: Literal["auto", "bidirectional", "astar", "alt", "dijkstra"] = "auto",
        departure_time: Any = None,
        arrival_time: Any = None,
        max_transfers: int | None = None,
        min_transfer_min: float | None = None,
        stat: WindowStat | None = None,
        turn_cost: float | None = None,
        turn_angle: float = 45.0,
    ) -> tuple[float, list[Any]]:
        """Return the cost and node route of one shortest path. See :func:`iduedu.shortest_path`.

        Examples:
            >>> import iduedu
            >>> import geopandas as gpd
            >>> graph = iduedu.load_example("graph")
            >>> stations = gpd.GeoSeries(gpd.points_from_xy([30.2345, 30.2783], [59.9486, 59.9427]), crs=4326)
            >>> start, end = graph.nearest_nodes(stations.to_frame("geometry"))
            >>> minutes, path = graph.shortest_path(start, end)
            >>> round(minutes, 1)
            15.2
            >>> graph.path_to_edges(path).groupby("type")["time_min"].sum().round(1)
            type
            alighting          0.0
            boarding           3.3
            subway             3.1
            subway_entrance    4.6
            subway_exit        3.9
            subway_station     0.0
            walk               0.4
            Name: time_min, dtype: float64
        """

        from iduedu.graph.shortest_paths import shortest_path

        return shortest_path(
            self,
            source_node,
            target_node,
            weight=weight,
            cutoff=cutoff,
            method=method,
            departure_time=departure_time,
            arrival_time=arrival_time,
            max_transfers=max_transfers,
            min_transfer_min=min_transfer_min,
            stat=stat,
            turn_cost=turn_cost,
            turn_angle=turn_angle,
        )

    def k_shortest_paths(
        self,
        source_node: Any,
        target_node: Any,
        k: int,
        *,
        weight: Literal["length_meter", "time_min"] = "time_min",
        cutoff: float | None = None,
        max_workers: int | None = None,
        departure_time: Any = None,
        arrival_time: Any = None,
        max_transfers: int | None = None,
        min_transfer_min: float | None = None,
        stat: WindowStat | None = None,
    ) -> pd.DataFrame:
        """Return up to k shortest loopless paths. See :func:`iduedu.k_shortest_paths`.

        Examples:
            >>> import iduedu
            >>> walk = iduedu.load_example("walk")
            >>> homes = iduedu.load_example("buildings").nlargest(2, "resident_number")
            >>> start, end = walk.nearest_nodes(homes)
            >>> routes = walk.k_shortest_paths(start, end, k=3, weight="length_meter")
            >>> routes["dist"].round(1).tolist()
            [1053.2, 1053.7, 1067.9]
        """

        from iduedu.graph.shortest_paths import k_shortest_paths

        return k_shortest_paths(
            self,
            source_node,
            target_node,
            k,
            weight=weight,
            cutoff=cutoff,
            max_workers=max_workers,
            departure_time=departure_time,
            arrival_time=arrival_time,
            max_transfers=max_transfers,
            min_transfer_min=min_transfer_min,
            stat=stat,
        )

    def alternative_paths(
        self,
        source_node: Any,
        target_node: Any,
        k: int = 3,
        *,
        weight: Literal["length_meter", "time_min"] = "time_min",
        penalty: float = 1.5,
        max_overlap: float = 0.7,
        max_cost_ratio: float = 1.4,
        cutoff: float | None = None,
        departure_time: Any = None,
        arrival_time: Any = None,
        max_transfers: int | None = None,
        min_transfer_min: float | None = None,
        stat: WindowStat | None = None,
        turn_cost: float | None = None,
        turn_angle: float = 45.0,
    ) -> pd.DataFrame:
        """Return up to k distinct routes by the penalty method. See :func:`iduedu.alternative_paths`.

        Examples:
            >>> import iduedu
            >>> walk = iduedu.load_example("walk")
            >>> homes = iduedu.load_example("buildings").nlargest(2, "resident_number")
            >>> start, end = walk.nearest_nodes(homes)
            >>> routes = walk.alternative_paths(start, end, k=3, weight="length_meter")
            >>> routes["dist"].round(0).astype(int).tolist()
            [1053, 1236, 1368]
        """

        from iduedu.graph.shortest_paths import alternative_paths

        return alternative_paths(
            self,
            source_node,
            target_node,
            k,
            weight=weight,
            penalty=penalty,
            max_overlap=max_overlap,
            max_cost_ratio=max_cost_ratio,
            cutoff=cutoff,
            departure_time=departure_time,
            arrival_time=arrival_time,
            max_transfers=max_transfers,
            min_transfer_min=min_transfer_min,
            stat=stat,
            turn_cost=turn_cost,
            turn_angle=turn_angle,
        )

    def multi_source_dijkstra_nearest_source(
        self,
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
        """Find the nearest source node and distance for each reachable graph node.

        Time windows and stat follow :func:`iduedu.multi_source_dijkstra_nearest_source`.

        See also:
            https://iduclub.github.io/IduEdu/examples/shortest_paths.html

        Examples:
            >>> import iduedu
            >>> walk = iduedu.load_example("walk")
            >>> stops = walk.nodes_gdf.sample(3, random_state=1).index  # nodes of three places
            >>> nearest = walk.multi_source_dijkstra_nearest_source(source_nodes=stops, cutoff=15)
            >>> nearest["source_node"].value_counts()  # how many nodes are nearest to every place
            source_node
            14673    3179
            2264     2950
            570      2435
            Name: count, dtype: int64
        """

        from iduedu.graph.shortest_paths import multi_source_dijkstra_nearest_source

        return multi_source_dijkstra_nearest_source(
            self,
            source_nodes=source_nodes,
            gdf_sources=gdf_sources,
            graph_node_column=graph_node_column,
            weight=weight,
            cutoff=cutoff,
            reverse=reverse,
            dtype=dtype,
            departure_time=departure_time,
            max_transfers=max_transfers,
            min_transfer_min=min_transfer_min,
            arrival_time=arrival_time,
            stat=stat,
        )

    @renamed_parameters(origins_nodes="origin_nodes")
    def od_matrix(
        self,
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
        output: Literal["distances", "paths", "both"] = "distances",
        path_storage: Literal["eager", "lazy"] = "eager",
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
    ) -> pd.DataFrame | ShortestPathResult | np.ndarray | sparse.csr_array:
        """Calculate an OD matrix of shortest paths on this graph.

        Time windows, ``stat``, and ``turn_cost`` follow :func:`iduedu.od_matrix`.

        See also:
            https://iduclub.github.io/IduEdu/examples/shortest_paths.html

        Examples:
            >>> import iduedu
            >>> walk = iduedu.load_example("walk")
            >>> buildings = iduedu.load_example("buildings")
            >>> homes = buildings.nlargest(2, "resident_number")
            >>> offices = buildings[buildings["resident_number"] == 0].head(3)
            >>> minutes = walk.od_matrix(gdf_origins=homes, gdf_destinations=offices)
            >>> minutes.sparse.to_dense().astype(float).round(1)  # rows are homes, columns are offices
                   0     1     14
            676  17.2  20.3  31.5
            156  21.8  26.8  38.0
        """

        from iduedu.graph.shortest_paths import od_matrix

        return od_matrix(
            self,
            gdf_origins=gdf_origins,
            gdf_destinations=gdf_destinations,
            origin_nodes=origin_nodes,
            destination_nodes=destination_nodes,
            graph_node_column=graph_node_column,
            weight=weight,
            dtype=dtype,
            threshold=threshold,
            max_workers=max_workers,
            cutoff=cutoff,
            output=output,
            path_storage=path_storage,
            mode=mode,
            batch_size=batch_size,
            method=method,
            distance_format=distance_format,
            departure_time=departure_time,
            max_transfers=max_transfers,
            min_transfer_min=min_transfer_min,
            arrival_time=arrival_time,
            stat=stat,
            turn_cost=turn_cost,
            turn_angle=turn_angle,
        )

    @renamed_parameters(origins_nodes="origin_nodes")
    def iter_od_matrix(
        self,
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
        output: Literal["distances", "paths", "both"] = "distances",
        path_storage: Literal["eager", "lazy"] = "eager",
        mode: Literal["all_to_all", "pairwise"] = "all_to_all",
        batch_size: int = 256,
        method: Literal["auto", "bidirectional", "astar", "alt", "dijkstra", "ch"] = "auto",
        distance_format: DistanceFormat = "frame",
        departure_time: Any = None,
        max_transfers: int | None = None,
        min_transfer_min: float | None = None,
        arrival_time: Any = None,
        stat: WindowStat | None = None,
    ) -> Iterator[pd.DataFrame | ShortestPathResult | np.ndarray | sparse.csr_array]:
        """Yield OD origin-row blocks. See :func:`iduedu.iter_od_matrix`.

        Time windows and stat follow :func:`iduedu.iter_od_matrix`.

        Examples:
            >>> import iduedu
            >>> walk = iduedu.load_example("walk")
            >>> homes = walk.nearest_nodes(iduedu.load_example("buildings").nlargest(100, "resident_number"))
            >>> blocks = walk.iter_od_matrix(origin_nodes=homes, destination_nodes=homes, batch_size=40)
            >>> for block in blocks:
            ...     print(f"{len(block)} origins, mean time {block.sparse.to_dense().to_numpy().mean():.1f} min")
            40 origins, mean time 14.2 min
            40 origins, mean time 13.5 min
            20 origins, mean time 13.2 min
        """
        from iduedu.graph.routing import iter_od_matrix

        return iter_od_matrix(
            self,
            gdf_origins=gdf_origins,
            gdf_destinations=gdf_destinations,
            origin_nodes=origin_nodes,
            destination_nodes=destination_nodes,
            graph_node_column=graph_node_column,
            weight=weight,
            dtype=dtype,
            threshold=threshold,
            max_workers=max_workers,
            cutoff=cutoff,
            output=output,
            path_storage=path_storage,
            mode=mode,
            batch_size=batch_size,
            method=method,
            distance_format=distance_format,
            departure_time=departure_time,
            max_transfers=max_transfers,
            min_transfer_min=min_transfer_min,
            arrival_time=arrival_time,
            stat=stat,
        )

    def path_to_edges(
        self,
        path: Iterable[Any],
        *,
        weight: Literal["length_meter", "time_min"] = "time_min",
    ) -> gpd.GeoDataFrame:
        """Convert an ordered node path to ordered graph edges.

        Examples:
            >>> import iduedu
            >>> walk = iduedu.load_example("walk")
            >>> homes = iduedu.load_example("buildings").nlargest(2, "resident_number")
            >>> start, end = walk.nearest_nodes(homes)
            >>> _, path = walk.shortest_path(start, end, weight="length_meter")
            >>> edges = walk.path_to_edges(path, weight="length_meter")
            >>> edges.groupby("highway")["length_meter"].sum().round(0)
            highway
            footway    810.0
            service    243.0
            Name: length_meter, dtype: float64
        """

        from iduedu.graph.shortest_paths import path_to_edges

        return path_to_edges(self, path, weight=weight)

    @classmethod
    def from_nx_graph(
        cls,
        nx_graph,
        restore_edge_geom: bool = False,
        *,
        check_oneway: bool = True,
        oneway_column: str = "oneway",
    ) -> "UrbanGraph":
        """Create an ``UrbanGraph`` from a NetworkX graph.

        This constructor is useful for graphs received from external libraries when
        they already contain node coordinates, CRS metadata and edge attributes such as
        ``length_meter`` and ``time_min``. The conversion itself is performed by
        :func:`iduedu.nx_graph2urban_graph`.

        Args:
            nx_graph: NetworkX graph, directed graph, multigraph or multidigraph.
            restore_edge_geom: If ``True``, empty edge geometries are restored as
                straight segments between endpoint nodes.
            check_oneway: If ``True`` and ``oneway_column`` exists on edges, that column
                is used as the edge direction column.
            oneway_column: Boolean edge attribute that marks one-way movement.

        Returns:
            Converted ``UrbanGraph`` instance.

        Examples:
            >>> import iduedu
            >>> walk = iduedu.load_example("walk")
            >>> restored = iduedu.UrbanGraph.from_nx_graph(walk.to_nx_graph())
            >>> len(restored.nodes_gdf)
            21995
        """

        from .adapters import nx_graph2urban_graph

        return nx_graph2urban_graph(
            nx_graph,
            restore_edge_geom,
            check_oneway=check_oneway,
            oneway_column=oneway_column,
        )

    def to_nx_graph(self):
        """Convert this graph to a NetworkX graph.

        The method delegates to :func:`iduedu.urban_graph2nx_graph` and
        preserves node and edge attributes where possible.

        Returns:
            NetworkX graph type matching this graph topology.

        Examples:
            >>> import iduedu
            >>> walk = iduedu.load_example("walk")
            >>> network = walk.to_nx_graph()
            >>> network.number_of_nodes()
            21995
        """

        from .adapters import urban_graph2nx_graph

        return urban_graph2nx_graph(self)

    def simplify_multiedges(
        self, *, weight: str = "time_min", rule: Literal["min", "max"] = "min", inplace: bool = False
    ) -> "UrbanGraph":
        """Collapse a multigraph to a simple graph.

        For each node pair, one edge is selected by the ``weight`` column. ``rule="min"``
        keeps the smallest weight and ``rule="max"`` keeps the largest weight.
        Functional equivalent: :func:`iduedu.simplify_multiedges`.

        Args:
            weight: Edge column used to choose the representative edge.
            rule: Selection rule, either ``"min"`` or ``"max"``.
            inplace: If ``True``, replace this object with the simplified graph.

        Returns:
            Simplified ``UrbanGraph``.

        See also:
            https://iduclub.github.io/IduEdu/examples/graph_operations.html

        Examples:
            >>> import iduedu
            >>> walk = iduedu.load_example("walk")
            >>> simplified = walk.simplify_multiedges(weight="time_min", rule="min")
            >>> len(walk.edges_gdf) - len(simplified.edges_gdf)
            181
        """

        from iduedu.graph.transformers import simplify_multiedges

        simplified = simplify_multiedges(self, weight=weight, rule=rule)
        simplified.adjacency_weight = self.adjacency_weight

        if not inplace:
            return simplified

        self._replace_state_from(simplified)
        return self

    def relabel(self, *, inplace: bool = False) -> "UrbanGraph":
        """Relabel graph nodes to a dense ``RangeIndex``.

        Functional equivalent: :func:`iduedu.relabel_urban_graph`.

        Args:
            inplace: If ``True``, replace this object with the relabeled graph.

        Returns:
            ``UrbanGraph`` with updated node indexes and edge endpoints.

        See also:
            https://iduclub.github.io/IduEdu/examples/graph_operations.html

        Examples:
            >>> import iduedu
            >>> walk = iduedu.load_example("walk")
            >>> local = walk.clip(walk.nodes_gdf.geometry.head(1).buffer(500))
            >>> relabelled = local.relabel()
            >>> relabelled.nodes_gdf.index[:3].tolist()
            [0, 1, 2]
        """

        from .editors import relabel_urban_graph

        relabeled = relabel_urban_graph(self)

        if not inplace:
            return relabeled

        self._replace_state_from(relabeled)
        return self

    def clip(self, polygon, *, inplace: bool = False) -> "UrbanGraph":
        """Clip the graph by geometry and keep only nodes inside it.

        Edges are retained only when both endpoints remain in the graph. Node ids are
        preserved; call :meth:`relabel` if dense labels are needed. Functional
        equivalent: :func:`iduedu.clip_urban_graph`.

        Args:
            polygon: Shapely geometry in EPSG:4326 (as ``territory`` of the graph builders), or a
                GeoSeries / GeoDataFrame in any CRS.
            inplace: If ``True``, replace this object with the clipped graph.

        Returns:
            Clipped ``UrbanGraph``.

        See also:
            https://iduclub.github.io/IduEdu/examples/graph_operations.html

        Examples:
            >>> import iduedu
            >>> walk = iduedu.load_example("walk")
            >>> area = walk.nodes_gdf.geometry.head(1).buffer(500)
            >>> local = walk.clip(area)
            >>> len(local.edges_gdf)
            116
        """

        from .editors import clip_urban_graph

        clipped = clip_urban_graph(self, polygon)

        if not inplace:
            return clipped

        self._replace_state_from(clipped)
        return self

    def join(
        self,
        other: "UrbanGraph",
        *,
        graph_type: str | None = None,
        node_conflict: str = "left",
        inplace: bool = False,
    ) -> "UrbanGraph":
        """Join this graph with another compatible ``UrbanGraph``.

        Shared node indexes are allowed and resolved with ``node_conflict``. Duplicate
        edge keys are treated as conflicts.

        Args:
            other: Graph to append.
            graph_type: Optional graph type for the result. If ``None``, keep this graph
                type.
            node_conflict: Which side wins when node indexes overlap: ``"left"`` or
                ``"right"``.
            inplace: If ``True``, replace this object with the joined graph.

        Returns:
            Joined ``UrbanGraph``.

        See also:
            https://iduclub.github.io/IduEdu/examples/graph_operations.html

        Examples:
            >>> import iduedu
            >>> walk = iduedu.load_example("walk")
            >>> areas = walk.nodes_gdf.sample(2, random_state=1).geometry.buffer(200)
            >>> first, second = (walk.clip(areas.iloc[[i]]) for i in range(2))
            >>> joined = first.join(second)
            >>> len(joined.nodes_gdf)
            397
        """

        from iduedu.graph.editors import join_urban_graphs

        joined = join_urban_graphs(self, other, graph_type=graph_type, node_conflict=node_conflict)

        if not inplace:
            return joined

        self._replace_state_from(joined)
        return self

    def to_directed(
        self,
        *,
        edge_direction_column: str = "oneway",
        default_direction_value: bool = False,
        inplace: bool = False,
    ) -> "UrbanGraph":
        """Return a directed version of the graph with an edge direction column.

        Functional equivalent: :func:`iduedu.to_directed`.

        Args:
            edge_direction_column: Name of the boolean one-way edge column.
            default_direction_value: Value used for edges where the column is missing or
                null.
            inplace: If ``True``, replace this object with the directed graph.

        Returns:
            Directed ``UrbanGraph``.

        See also:
            https://iduclub.github.io/IduEdu/examples/graph_operations.html

        Examples:
            >>> import iduedu
            >>> walk = iduedu.load_example("walk")
            >>> directed = walk.to_directed()
            >>> directed.is_directed
            True
        """

        from iduedu.graph.transformers import to_directed

        directed = to_directed(
            self,
            edge_direction_column=edge_direction_column,
            default_direction_value=default_direction_value,
        )

        if not inplace:
            return directed

        self._replace_state_from(directed)
        return self

    def to_undirected(self, *, inplace: bool = False) -> "UrbanGraph":
        """Return an undirected version of the graph.

        Functional equivalent: :func:`iduedu.to_undirected`.

        Args:
            inplace: If ``True``, replace this object with the undirected graph.

        Returns:
            Undirected ``UrbanGraph``.

        See also:
            https://iduclub.github.io/IduEdu/examples/graph_operations.html

        Examples:
            >>> import iduedu
            >>> graph = iduedu.load_example("graph")
            >>> undirected = graph.to_undirected()
            >>> undirected.is_directed
            False
        """

        from .transformers import to_undirected

        undirected = to_undirected(self)

        if not inplace:
            return undirected

        self._replace_state_from(undirected)
        return self

    @renamed_parameters(objects_gdf="gdf_objects")
    def nearest_nodes(
        self,
        gdf_objects: gpd.GeoDataFrame,
        *,
        graph_node_column: str = "graph_node_id",
    ) -> pd.Series:
        """Return nearest graph node ids for object geometries.

        Functional equivalent: :func:`iduedu.nearest_nodes`.

        Args:
            gdf_objects: GeoDataFrame with geometries to match to graph nodes.
            graph_node_column: Name assigned to the returned ``Series``.

        Returns:
            Series indexed like ``gdf_objects`` with nearest node ids as values.

        See also:
            https://iduclub.github.io/IduEdu/examples/objects_and_nearest_nodes.html

        Examples:
            >>> import iduedu
            >>> walk = iduedu.load_example("walk")
            >>> buildings = iduedu.load_example("buildings").head(3)
            >>> matches = walk.nearest_nodes(buildings)
            >>> matches.tolist()
            [19639, 2000, 20224]
        """

        from iduedu.graph.graph_inputs import nearest_nodes

        return nearest_nodes(self, gdf_objects, graph_node_column=graph_node_column)

    @renamed_parameters(objects_gdf="gdf_objects")
    def nearest_edges(self, gdf_objects: gpd.GeoDataFrame, *, max_dist: float | None = None) -> pd.DataFrame:
        """Return the nearest graph edge for each object, with the distance and the position along it.

        Functional equivalent: :func:`iduedu.nearest_edges`.

        Examples:
            >>> import iduedu
            >>> walk = iduedu.load_example("walk")
            >>> homes = iduedu.load_example("buildings").head(3)
            >>> walk.nearest_edges(homes).round(1)
               edge     u      v  k  dist  along
            0  1175   830  19639  0  12.8   12.1
            1  2996  2023   2000  0  39.5  133.4
            2  6177  4201  20224  0   9.5   20.7
        """

        from iduedu.graph.graph_inputs import nearest_edges

        return nearest_edges(self, gdf_objects, max_dist=max_dist)

    def unique_segments(self, *, precision: float = 0.01) -> gpd.GeoDataFrame:
        """Return the straight segments of the edge geometries, each physical segment once.

        Functional equivalent: :func:`iduedu.unique_segments`.

        Examples:
            >>> import iduedu
            >>> walk = iduedu.load_example("walk")
            >>> segments = walk.unique_segments()
            >>> round(float(segments.geometry.length.sum()) / 1000, 1)
            725.9
        """

        from iduedu.graph.segments import unique_segments

        return unique_segments(self, precision=precision)

    def consolidate_intersections(
        self, tolerance: float = 10.0, *, max_span: float | None = None, return_mapping: bool = False
    ):
        """Merge groups of nearby nodes, such as the nodes of one junction, into one node.

        Functional equivalent: :func:`iduedu.consolidate_intersections`.

        Examples:
            >>> import iduedu
            >>> walk = iduedu.load_example("walk")
            >>> merged = walk.consolidate_intersections(tolerance=15)
            >>> [int((graph.streets_per_node() >= 3).sum()) for graph in (walk, merged)]  # junctions before and after
            [14244, 7751]
        """

        from iduedu.graph.transformers import consolidate_intersections

        return consolidate_intersections(self, tolerance, max_span=max_span, return_mapping=return_mapping)

    def find_gaps(
        self,
        max_gap: float = 20.0,
        *,
        min_ratio: float = 3.0,
        min_saving: float = 60.0,
        barriers=None,
        dead_ends_only: bool = True,
        edge_types: Iterable[str] | None = None,
        max_workers: int | None = None,
    ) -> gpd.GeoDataFrame:
        """Find places where the network stops short of a nearby street that is far away along the network.

        Functional equivalent: :func:`iduedu.find_network_gaps`.

        Examples:
            >>> import iduedu
            >>> walk = iduedu.load_example("walk")
            >>> buildings = iduedu.load_example("buildings")
            >>> gaps = walk.find_gaps(max_gap=10, barriers=buildings)
            >>> gaps.nlargest(3, "network_meter")[["node", "gap_meter", "network_meter"]].round(1)
                  node  gap_meter  network_meter
            617  22023        9.9         2624.3
            17   21293        1.7         2400.6
            322  19442        7.0         1377.5
        """

        from iduedu.graph.gaps import find_network_gaps

        return find_network_gaps(
            self,
            max_gap,
            min_ratio=min_ratio,
            min_saving=min_saving,
            barriers=barriers,
            dead_ends_only=dead_ends_only,
            edge_types=edge_types,
            max_workers=max_workers,
        )

    def close_gaps(self, gaps: gpd.GeoDataFrame, *, speed_kmh: float = 5.0) -> "UrbanGraph":
        """Return a graph with the gaps of :meth:`find_gaps` added as edges that can be travelled both ways.

        Functional equivalent: :func:`iduedu.close_network_gaps`.

        Examples:
            >>> import iduedu
            >>> walk = iduedu.load_example("walk")
            >>> gaps = walk.find_gaps(max_gap=10)
            >>> joined = walk.close_gaps(gaps)
            >>> [int((graph.streets_per_node() == 1).sum()) for graph in (walk, joined)]  # dead ends before and after
            [4878, 4096]
        """

        from iduedu.graph.gaps import close_network_gaps

        return close_network_gaps(self, gaps, speed_kmh=speed_kmh)

    @renamed_parameters(objects_gdf="gdf_objects")
    def project_objects(
        self,
        gdf_objects: gpd.GeoDataFrame,
        speed_m_per_min: float,
        *,
        max_dist: float | None = None,
        add_link_edge: bool = True,
        inplace: bool = False,
    ) -> tuple["UrbanGraph", pd.Series]:
        """Project objects onto nearest graph edges and add them to the graph.

        The method creates graph nodes for objects, projects their representative points
        onto nearest edges, splits those edges when needed and adds connector edges. It
        is convenient for in-memory preparation of buildings, services or other objects
        before OD-matrix calculations. For backend workflows where graph changes should
        be persisted separately, use :func:`iduedu.project_objects2urban_graph`.

        Args:
            gdf_objects: Objects with a unique index and geometry. The index becomes the
                ``object2node_map`` index.
            speed_m_per_min: Movement speed on connector edges, in metres per minute.
                For 5 km/h use ``5 * 1000 / 60``.
            max_dist: Optional maximum distance to the nearest edge. If ``None``, no
                distance limit is applied.
            add_link_edge: If ``True``, create a dedicated object node and connector
                edge. If ``False``, map objects to projection nodes on the graph.
            inplace: If ``True``, apply changes to this graph.

        Returns:
            Pair ``(graph, object2node_map)``. ``object2node_map`` is indexed by the
            original object index and contains graph node ids.

        See also:
            https://iduclub.github.io/IduEdu/examples/objects_and_nearest_nodes.html

        Examples:
            >>> import iduedu
            >>> walk = iduedu.load_example("walk")
            >>> offices = iduedu.load_example("buildings").head(3)
            >>> after, nodes = walk.project_objects(offices, speed_m_per_min=80)
            >>> print(len(after.nodes_gdf) - len(walk.nodes_gdf), "more nodes")
            4 more nodes
        """

        from iduedu.graph.editors import apply_urban_graph_changes, project_objects2urban_graph

        graph = self if inplace else self.copy()
        changes, object2node_map = project_objects2urban_graph(
            graph,
            gdf_objects,
            speed_m_per_min,
            max_dist=max_dist,
            add_link_edge=add_link_edge,
        )

        changed_graph = apply_urban_graph_changes(graph, changes)
        changed_graph.adjacency_weight = graph.adjacency_weight

        if not inplace:
            return changed_graph, object2node_map

        self._replace_state_from(changed_graph)
        return self, object2node_map

    def graph_stats(
        self,
        *,
        area: BaseGeometry | gpd.GeoSeries | gpd.GeoDataFrame | None = None,
        zones: gpd.GeoSeries | gpd.GeoDataFrame | None = None,
        edge_types: Iterable[str] | None = None,
        boundary_buffer: float | None = 1.0,
        precision: float = 0.01,
    ) -> pd.Series | pd.DataFrame:
        """Measures of size, density, shape and connectivity of the street network.

        Functional equivalent: :func:`iduedu.graph_stats`.

        Examples:
            >>> import iduedu
            >>> walk = iduedu.load_example("walk")
            >>> stats = walk.graph_stats()
            >>> stats[["street_length_total", "intersection_count", "dead_end_count", "circuity_mean"]].round(2)
            street_length_total    725863.90
            intersection_count      14244.00
            dead_end_count           4878.00
            circuity_mean               1.05
            Name: value, dtype: float64
        """

        from iduedu.graph.stats import graph_stats

        return graph_stats(
            self, area=area, zones=zones, edge_types=edge_types, boundary_buffer=boundary_buffer, precision=precision
        )

    def edge_stats(
        self,
        by: str = "type",
        *,
        area: BaseGeometry | gpd.GeoSeries | gpd.GeoDataFrame | None = None,
        precision: float = 0.01,
    ) -> pd.DataFrame:
        """Edge counts, lengths and speeds for every value of an edge column.

        Functional equivalent: :func:`iduedu.edge_stats`.

        Examples:
            >>> import iduedu
            >>> walk = iduedu.load_example("walk")
            >>> walk.edge_stats(by="highway")[["length_km"]].head(3).round(1)
                         length_km
            highway
            footway          413.1
            service          246.7
            residential       26.5
        """

        from iduedu.graph.stats import edge_stats

        return edge_stats(self, by, area=area, precision=precision)

    def transport_stats(
        self,
        *,
        modes: Iterable[str] | None = None,
    ) -> pd.DataFrame:
        """Stops, routes and stop spacing of every public-transport mode.

        Functional equivalent: :func:`iduedu.transport_stats`.

        Examples:
            >>> import iduedu
            >>> graph = iduedu.load_example("graph")
            >>> stats = graph.transport_stats()
            >>> stats[["stop_count", "route_count", "stop_spacing_mean"]].round(0).astype(int)
                        stop_count  route_count  stop_spacing_mean
            mode
            bus                616           18                446
            trolleybus         213            6                447
            tram                86            4                425
            subway               6            1               2192
        """

        from iduedu.graph.stats import transport_stats

        return transport_stats(self, modes=modes)

    def local_stats(
        self,
        radius: float | Iterable[float],
        *,
        weight: str = "length_meter",
        nodes: Iterable[Any] | None = None,
        edge_types: Iterable[str] | None = None,
        max_workers: int | None = None,
    ) -> pd.DataFrame:
        """Network measures around every node, within a travel cost along the network.

        Functional equivalent: :func:`iduedu.local_stats`.

        Examples:
            >>> import iduedu
            >>> walk = iduedu.load_example("walk")
            >>> homes = walk.nearest_nodes(iduedu.load_example("buildings").nlargest(3, "resident_number"))
            >>> stats = walk.local_stats(radius=500, nodes=homes)
            >>> stats[["street_length_500", "intersection_count_500"]].round(0).astype(int)
                  street_length_500  intersection_count_500
            node
            325                9955                     213
            25                 4711                      49
            1180              19743                     337
        """

        from iduedu.graph.stats import local_stats

        return local_stats(self, radius, weight=weight, nodes=nodes, edge_types=edge_types, max_workers=max_workers)

    def streets_per_node(
        self,
        *,
        edge_types: Iterable[str] | None = None,
    ) -> pd.Series:
        """Number of streets that meet at every node.

        Functional equivalent: :func:`iduedu.streets_per_node`.

        Examples:
            >>> import iduedu
            >>> walk = iduedu.load_example("walk")
            >>> walk.streets_per_node().value_counts().sort_index()  # nodes by the number of streets
            streets
            1     4878
            2     2873
            3    10015
            4     4127
            5       94
            6        7
            7        1
            Name: count, dtype: int64
        """

        from iduedu.graph.stats import streets_per_node

        return streets_per_node(self, edge_types=edge_types)

    @renamed_parameters(origins_nodes="origin_nodes")
    def route_directness(
        self,
        *,
        origin_nodes: Iterable[Any] | None = None,
        destination_nodes: Iterable[Any] | None = None,
        gdf_origins: pd.DataFrame | None = None,
        gdf_destinations: pd.DataFrame | None = None,
        graph_node_column: str = "graph_node_id",
        sample: int = 200,
        seed: int | None = 0,
        max_workers: int | None = None,
    ) -> pd.DataFrame:
        """Ratio of network to straight distance between origins and destinations.

        Functional equivalent: :func:`iduedu.route_directness`.

        Examples:
            >>> import iduedu
            >>> walk = iduedu.load_example("walk")
            >>> homes = iduedu.load_example("buildings").nlargest(3, "resident_number")
            >>> walk.route_directness(gdf_origins=homes, gdf_destinations=homes).round(2)
                  676   156   743
            676   NaN  1.36  1.27
            156  1.36   NaN  1.09
            743  1.27  1.09   NaN
        """

        from iduedu.graph.stats import route_directness

        return route_directness(
            self,
            origin_nodes=origin_nodes,
            destination_nodes=destination_nodes,
            gdf_origins=gdf_origins,
            gdf_destinations=gdf_destinations,
            graph_node_column=graph_node_column,
            sample=sample,
            seed=seed,
            max_workers=max_workers,
        )

    @renamed_parameters(origins_nodes="origin_nodes")
    def nearest_objects(
        self,
        *,
        gdf_origins: pd.DataFrame | None = None,
        gdf_objects: pd.DataFrame | None = None,
        origin_nodes: Iterable[Any] | None = None,
        object_nodes: Iterable[Any] | None = None,
        k: int = 1,
        cutoff: float | None = None,
        weight: Literal["length_meter", "time_min"] = "time_min",
        direction: Literal["from", "to"] = "from",
        graph_node_column: str = "graph_node_id",
        max_workers: int | None = None,
        departure_time: Any = None,
        arrival_time: Any = None,
        max_transfers: int | None = None,
        min_transfer_min: float | None = None,
    ) -> pd.DataFrame:
        """Find the ``k`` nearest objects of every origin along the network.

        Functional equivalent: :func:`iduedu.nearest_objects`.

        Examples:
            >>> import iduedu
            >>> walk = iduedu.load_example("walk")
            >>> buildings = iduedu.load_example("buildings")
            >>> homes = buildings.nlargest(2, "resident_number")
            >>> offices = buildings[buildings["resident_number"] == 0]
            >>> walk.nearest_objects(gdf_origins=homes, gdf_objects=offices, k=2)["dist"].round(1)
            origin  rank
            676     1       0.8
                    2       0.8
            156     1       0.2
                    2       0.2
            Name: dist, dtype: float32
        """

        from iduedu.graph.aggregations import nearest_objects

        return nearest_objects(
            self,
            gdf_origins=gdf_origins,
            gdf_objects=gdf_objects,
            origin_nodes=origin_nodes,
            object_nodes=object_nodes,
            k=k,
            cutoff=cutoff,
            weight=weight,
            direction=direction,
            graph_node_column=graph_node_column,
            max_workers=max_workers,
            departure_time=departure_time,
            arrival_time=arrival_time,
            max_transfers=max_transfers,
            min_transfer_min=min_transfer_min,
        )

    @renamed_parameters(origins_nodes="origin_nodes")
    def aggregate_objects(
        self,
        cutoff: float | Iterable[float],
        *,
        gdf_origins: pd.DataFrame | None = None,
        gdf_objects: pd.DataFrame | None = None,
        origin_nodes: Iterable[Any] | None = None,
        object_nodes: Iterable[Any] | None = None,
        columns: Iterable[str] | None = None,
        weight: Literal["length_meter", "time_min"] = "time_min",
        decay: Literal["linear", "exp", "inverse"] | None = None,
        beta: float | Iterable[float] | None = None,
        direction: Literal["from", "to"] = "from",
        graph_node_column: str = "graph_node_id",
        max_workers: int | None = None,
        departure_time: Any = None,
        arrival_time: Any = None,
        max_transfers: int | None = None,
        min_transfer_min: float | None = None,
        stat: WindowStat | None = None,
    ) -> pd.DataFrame:
        """Count objects and sum their values within a travel cost of every origin.

        Time windows and stat follow :func:`iduedu.aggregate_objects`.

        Functional equivalent: :func:`iduedu.aggregate_objects`.

        Examples:
            >>> import iduedu
            >>> walk = iduedu.load_example("walk")
            >>> homes = iduedu.load_example("buildings").query("resident_number > 0")
            >>> places = homes.head(3)
            >>> people = walk.aggregate_objects(
            ...     [5, 10], gdf_origins=places, gdf_objects=homes, columns=["resident_number"]
            ... )
            >>> people[["resident_number_sum_5", "resident_number_sum_10"]].astype(int)
                resident_number_sum_5  resident_number_sum_10
            15                   2278                    9814
            16                   4211                   10275
            18                   4132                   12469
        """

        from iduedu.graph.aggregations import aggregate_objects

        return aggregate_objects(
            self,
            cutoff,
            gdf_origins=gdf_origins,
            gdf_objects=gdf_objects,
            origin_nodes=origin_nodes,
            object_nodes=object_nodes,
            columns=columns,
            weight=weight,
            decay=decay,
            beta=beta,
            direction=direction,
            graph_node_column=graph_node_column,
            max_workers=max_workers,
            departure_time=departure_time,
            arrival_time=arrival_time,
            max_transfers=max_transfers,
            min_transfer_min=min_transfer_min,
            stat=stat,
        )

    @renamed_parameters(origins_nodes="origin_nodes")
    def diversity(
        self,
        cutoff: float | Iterable[float],
        category: str,
        *,
        gdf_objects: pd.DataFrame,
        gdf_origins: pd.DataFrame | None = None,
        origin_nodes: Iterable[Any] | None = None,
        values: str | None = None,
        hill_order: float = 2.0,
        weight: Literal["length_meter", "time_min"] = "time_min",
        decay: Literal["linear", "exp", "inverse"] | None = None,
        beta: float | Iterable[float] | None = None,
        direction: Literal["from", "to"] = "from",
        graph_node_column: str = "graph_node_id",
        max_workers: int | None = None,
        departure_time: Any = None,
        arrival_time: Any = None,
        max_transfers: int | None = None,
        min_transfer_min: float | None = None,
        stat: WindowStat | None = None,
    ) -> pd.DataFrame:
        """Diversity of object categories within a travel cost of every origin.

        Time windows and stat follow :func:`iduedu.diversity`.

        Functional equivalent: :func:`iduedu.diversity`.

        Examples:
            >>> import iduedu
            >>> walk = iduedu.load_example("walk")
            >>> buildings = iduedu.load_example("buildings").dropna(subset=["storeys_count"])
            >>> mix = walk.diversity(5, "storeys_count", gdf_origins=buildings.head(3), gdf_objects=buildings)
            >>> mix[["richness_5", "hill_5"]].round(1)  # different heights around, and equally common ones
               richness_5  hill_5
            2           7     5.7
            3           7     5.9
            5           7     5.0
        """

        from iduedu.graph.aggregations import diversity

        return diversity(
            self,
            cutoff,
            category,
            gdf_objects=gdf_objects,
            gdf_origins=gdf_origins,
            origin_nodes=origin_nodes,
            values=values,
            hill_order=hill_order,
            weight=weight,
            decay=decay,
            beta=beta,
            direction=direction,
            graph_node_column=graph_node_column,
            max_workers=max_workers,
            departure_time=departure_time,
            arrival_time=arrival_time,
            max_transfers=max_transfers,
            min_transfer_min=min_transfer_min,
            stat=stat,
        )

    def steiner_tree(
        self, groups: "Groups", *, weight: str = "time_min", max_workers: int | None = None
    ) -> "SteinerTree":
        """Connect terminal groups with :func:`iduedu.steiner_tree`.

        Examples:
            >>> import iduedu
            >>> walk = iduedu.load_example("walk")
            >>> homes = walk.nearest_nodes(iduedu.load_example("buildings").nlargest(4, "resident_number"))
            >>> tree = walk.steiner_tree([[node] for node in homes], weight="length_meter")
            >>> print(f"{tree.cost:.0f} m of streets connect the houses")
            2523 m of streets connect the houses
        """
        from iduedu.graph.steiner import steiner_tree  # pylint: disable=import-outside-toplevel

        return steiner_tree(self, groups, weight=weight, max_workers=max_workers)

    def centrality(
        self,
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
        """Centralities of the nodes within travel-cost thresholds.

        Time windows and stat follow :func:`iduedu.centrality`.

        Functional equivalent: :func:`iduedu.centrality`.

        Examples:
            >>> import iduedu
            >>> walk = iduedu.load_example("walk")
            >>> area = iduedu.load_example("buildings").head(20)
            >>> scores = walk.centrality(["reach", "harmonic"], cutoffs=400, area=area)
            >>> scores.max().round(1)
            reach_400       593.0
            harmonic_400      4.4
            dtype: float64
        """

        from iduedu.graph.centrality import centrality

        return centrality(
            self,
            measures,
            cutoffs=cutoffs,
            weight=weight,
            beta=beta,
            node_weights=node_weights,
            direction=direction,
            area=area,
            sample=sample,
            seed=seed,
            max_workers=max_workers,
            departure_time=departure_time,
            arrival_time=arrival_time,
            max_transfers=max_transfers,
            min_transfer_min=min_transfer_min,
            stat=stat,
        )

    def edge_betweenness(
        self,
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
        """Betweenness of the edges within travel-cost thresholds.

        Functional equivalent: :func:`iduedu.edge_betweenness`.

        Examples:
            >>> import iduedu
            >>> walk = iduedu.load_example("walk")
            >>> scores = walk.edge_betweenness(cutoffs=500)
            >>> busiest = scores["betweenness_500"].idxmax()
            >>> print(walk.edges_gdf.loc[busiest, "highway"], round(float(scores["betweenness_500"].max())))
            footway 62036
        """

        from iduedu.graph.centrality import edge_betweenness

        return edge_betweenness(
            self,
            cutoffs=cutoffs,
            weight=weight,
            node_weights=node_weights,
            sample=sample,
            seed=seed,
            max_workers=max_workers,
            departure_time=departure_time,
            max_transfers=max_transfers,
            min_transfer_min=min_transfer_min,
            stat=stat,
            turn_cost=turn_cost,
            turn_angle=turn_angle,
            route_spread=route_spread,
            route_samples=route_samples,
        )

    def add_elevation(
        self,
        elevation: str | os.PathLike | gpd.GeoDataFrame | Callable,
        *,
        column: str = "elevation",
        method: Literal["linear", "nearest", "idw"] = "linear",
        sample_distance: float = 20.0,
        structure_columns: Iterable[str] = ("bridge", "tunnel"),
        band: int = 1,
    ) -> "UrbanGraph":
        """Return a copy of the graph with node heights and edge grades.

        Functional equivalent: :func:`iduedu.add_elevation`.

        Examples:
            >>> import iduedu
            >>> import geopandas as gpd
            >>> walk = iduedu.load_example("walk")
            >>> left, bottom, right, top = walk.nodes_gdf.total_bounds
            >>> corners = gpd.points_from_xy([left, right, right, left], [bottom, bottom, top, top])
            >>> heights = gpd.GeoDataFrame({"elevation": [2, 2, 40, 40]}, geometry=corners, crs=walk.crs)
            >>> hilly = walk.add_elevation(heights)
            >>> hilly.edges_gdf["ascent"].describe()[["mean", "max"]].round(2)
            mean    0.07
            max     3.32
            Name: ascent, dtype: float64
        """

        from iduedu.graph.elevation import add_elevation

        return add_elevation(
            self,
            elevation,
            column=column,
            method=method,
            sample_distance=sample_distance,
            structure_columns=structure_columns,
            band=band,
        )

    def apply_grade_speed(
        self,
        model: Literal["tobler", "cycling"] | Callable[[np.ndarray], np.ndarray] = "tobler",
        *,
        edge_types: Iterable[str] | None = None,
    ) -> "UrbanGraph":
        """Return a copy of the graph with travel times that depend on the grade.

        Functional equivalent: :func:`iduedu.apply_grade_speed`.

        Examples:
            >>> import iduedu
            >>> walk = iduedu.load_example("walk")
            >>> hilly = walk.add_elevation(lambda x, y: 0.1 * (y - y.min()))  # a slope of 10 % to the north
            >>> slower = hilly.apply_grade_speed("tobler")
            >>> south, north = walk.nodes_gdf.geometry.y.idxmin(), walk.nodes_gdf.geometry.y.idxmax()
            >>> [round(graph.shortest_path(south, north)[0]) for graph in (walk, slower)]  # minutes, flat and hilly
            [70, 79]
        """

        from iduedu.graph.elevation import apply_grade_speed

        return apply_grade_speed(self, model, edge_types=edge_types)
