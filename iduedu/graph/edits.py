"""Edits of a graph given by geometry: lines to add, and anchor lines that select the edges to remove or update.

Edits are stored as lines rather than node and edge ids, so they survive a rebuild of the graph from newer data, and
:func:`resolve_graph_edits` binds them to the current graph as an :class:`UrbanGraphChanges`.
"""

from collections.abc import Iterable
from dataclasses import dataclass, field
from functools import cached_property
from math import floor
from typing import Any, Literal

import geopandas as gpd
import numpy as np
import pandas as pd
import shapely
from shapely.geometry import LineString, Point

from iduedu.graph.edit_crossings import (
    _GRID,
    _along_intervals,
    _Crossings,
    _groups,
    _missing,
    _split_lines,
    _union_length,
)
from iduedu.graph.editors import UrbanGraphChanges, coordinate_node_ids
from iduedu.graph.graph_inputs import projected_crs
from iduedu.graph.urban_graph import UrbanGraph

REPORT_COLUMNS = ["kind", "edit", "reason", "coverage", "severity", "other", "other_kind", "options", "geometry"]
_SEVERITY = ("skipped", "warning", "info")
_KINDS = ("update", "remove", "node", "add")
_OPTIONS = {
    "no time_min or speed": ("remove line",),
    "both ends at one node": ("move end", "split line"),
    "edge already exists": ("remove line",),
    "no edges along the anchor": ("remove line",),
    "anchor not covered by the graph": ("split line", "remove line"),
    "end at another level": ("move end", "add node"),
    "passes over": ("add node",),
    "passes under": ("add node",),
    "crosses a major road": ("add node", "bridge or tunnel"),
    "crosses itself": ("split line",),
    "node is not connected": ("move end",),
    "crosses a barrier": ("bridge or tunnel",),
    "end near an edge": ("move end",),
    "end between two places": ("move end",),
    "along an edge": ("remove line",),
    "not connected": ("move end", "add node"),
}
_INPUT_ONLY = {"speed_kmh", "direction"}  # read from the edits, never stored on the edges


@dataclass(slots=True)
class GraphEdits:
    """Edits of a graph given by lines in any CRS, resolved by :func:`resolve_graph_edits`.

    Args:
        add: Lines of new edges. Columns other than ``geometry`` become edge attributes, except:
            ``time_min`` and ``length_meter`` (computed when absent), ``speed_kmh`` (gives ``time_min``
            when it is absent) and ``oneway`` (bool, default ``False``: the edge can be travelled both ways).
        remove: Anchor lines; the network along each of them is removed. An optional ``direction`` column
            (``"both"``, the default, or ``"along"``) limits a directed graph to the direction the anchor is
            drawn in.
        update: Anchor lines with the new values of the edges along them, in any columns except ``u``, ``v``
            and ``k``. A missing value keeps the old one. ``speed_kmh`` sets ``time_min`` (and ``speed_mpm``
            when the graph has it) from the edge length unless ``time_min`` is given. ``direction`` works as in
            ``remove``.
        nodes: Points in any CRS where a junction is wanted; other columns become attributes of the new nodes. A
            point at a crossing joins the lines at any level, a point on a street splits the street, and a point
            away from all lines and streets becomes a separate node.

    Raises:
        TypeError: If a table is not a GeoDataFrame.
        ValueError: If a table has no CRS, a duplicated index, geometries other than non-empty LineStrings,
            reserved edge columns, an unknown ``direction``, or invalid points in ``nodes``.

    Examples:
        >>> import iduedu
        >>> import geopandas as gpd
        >>> from shapely.geometry import LineString
        >>> walk = iduedu.load_example("walk")
        >>> ends = [(345009, 6647144), (344970, 6647131)]  # metres, across the water
        >>> bridge = gpd.GeoDataFrame({"bridge": ["yes"]}, geometry=[LineString(ends)], crs=walk.crs)
        >>> edits = iduedu.GraphEdits(add=bridge)
        >>> round(edits.add.length.sum())
        41
    """

    add: gpd.GeoDataFrame | None = None
    remove: gpd.GeoDataFrame | None = None
    update: gpd.GeoDataFrame | None = None
    nodes: gpd.GeoDataFrame | None = None

    def __post_init__(self) -> None:
        for name, table in (("add", self.add), ("remove", self.remove), ("update", self.update), ("nodes", self.nodes)):
            if table is None:
                continue
            if not isinstance(table, gpd.GeoDataFrame):
                raise TypeError(f"{name} must be GeoDataFrame, got {type(table).__name__}")
            if table.crs is None:
                raise ValueError(f"{name} needs a CRS")
            if table.index.has_duplicates:
                raise ValueError(f"{name}.index must be unique")
            geometry = table.geometry
            geometry_type = "Point" if name == "nodes" else "LineString"
            if (geometry.isna() | geometry.is_empty | (geometry.geom_type != geometry_type)).any():
                raise ValueError(f"All {name} geometries must be non-empty {geometry_type}")
            if name == "nodes":
                continue
            if (shapely.length(np.asarray(geometry.values)) <= 0).any():  # any CRS, so no GeoSeries.length
                raise ValueError(f"{name} contains lines of zero length")
            reserved = {"u", "v", "k"} & set(table.columns)
            if reserved:
                raise ValueError(f"{name} cannot set {sorted(reserved)}")
            if name != "add" and "direction" in table.columns:
                unknown = set(table["direction"].dropna()) - {"both", "along"}
                if unknown:
                    raise ValueError(f"{name}.direction must be 'both' or 'along', got {sorted(unknown)}")
        if self.update is not None and not set(self.update.columns) - {"geometry", "direction"}:
            raise ValueError("update has no value columns")


@dataclass(slots=True)
class _Target:
    """Part ``start .. end`` of the edge at ``position`` selected by an anchor."""

    order: int
    start: float
    end: float
    along: bool  # the edge geometry runs in the direction of the anchor
    direction: str
    values: dict[str, Any] | None  # None removes


@dataclass(frozen=True, slots=True)
class _NewNode:
    """Reference to a new node by its position in :class:`_NewNodes`, until the ids are assigned."""

    index: int


@dataclass
class _NewNodes:
    """New nodes keyed by position, so that one point gives one node."""

    pitch: float
    points: list[Point] = field(default_factory=list)
    xy: list[tuple[float, float]] = field(default_factory=list)
    cells: dict[tuple[int, int, float], list[int]] = field(default_factory=dict)
    attributes: dict[int, dict] = field(default_factory=dict)

    def at(self, point: Point, level: float = 0, xy=None) -> _NewNode:
        x, y = point.coords[0][:2] if xy is None else xy
        node = self._near(x, y, _GRID, level)
        if node is not None:
            return node
        index = len(self.points)
        self.points.append(point)
        self.xy.append((x, y))
        self.cells.setdefault((floor(x / self.pitch), floor(y / self.pitch), level), []).append(index)
        return _NewNode(index)

    def near(self, point: Point, tolerance: float, level: float = 0) -> _NewNode | None:
        return self._near(*point.coords[0][:2], tolerance, level) if self.points else None

    def _near(self, x, y, tolerance, level):
        pitch = self.pitch
        left, bottom = floor((x - tolerance) / pitch), floor((y - tolerance) / pitch)
        right, top = floor((x + tolerance) / pitch), floor((y + tolerance) / pitch)
        best, nearest = tolerance * tolerance, None
        for cx in range(left, right + 1):
            for cy in range(bottom, top + 1):
                for index in self.cells.get((cx, cy, level), ()):
                    px, py = self.xy[index]
                    distance = (px - x) ** 2 + (py - y) ** 2
                    if distance <= best and (distance < best or nearest is None or index < nearest):
                        best, nearest = distance, index
        return None if nearest is None else _NewNode(nearest)


def resolve_graph_edits(
    graph: UrbanGraph,
    edits: GraphEdits,
    *,
    tolerance: float = 5.0,
    speed_kmh: float | None = None,
    min_coverage: float = 0.5,
    node_ids: Literal["next", "coordinates"] = "next",
    edge_types: Iterable[str] | None = None,
    crossings: Literal["split", "ignore"] = "split",
    barriers=None,
    separate_highways: Iterable[str] = ("motorway", "motorway_link", "trunk", "trunk_link"),
) -> tuple[UrbanGraphChanges, gpd.GeoDataFrame]:
    """Bind geometric edits to the current graph and report the places to check.

    Anchors of ``remove`` and ``update`` select the edges that lie along them within ``tolerance``; an edge
    covered only in part is split at the ends of the anchor, and only the covered part is changed. Crossing
    streets are not selected: the edge has to run along the anchor. Each end of an ``add`` line is attached to
    a node within ``tolerance``, or splits the nearest edge or other added line there, or becomes a new node.

    An added line that crosses an edge or another added line at the same level is joined to it: both are split at
    one node. The level is the number in ``layer``, otherwise 1 for a ``bridge``, -1 for a ``tunnel`` and 0 for the
    ground and for passages through buildings. Lines at different levels pass without a junction, and so do a major
    road and a line outside the major-road classes (``separate_highways``), with a warning. A point of ``edits.nodes``
    at the crossing joins them in any case. Bridge and tunnel endpoints connect at ground level. A ground-level line
    is never attached below a bridge. Split lines keep their attributes, with length and travel time apportioned
    by the length of each piece.

    Edits that cannot be bound are skipped and reported without raising an exception, so a stored scenario can
    still be applied after the graph is rebuilt.

    Args:
        graph: Graph in a projected CRS; ``tolerance`` is in its units.
        edits: Edits to bind.
        tolerance: Search distance for nodes and edges, in metres for the graphs of the builders.
        speed_kmh: Speed of added lines that have neither ``time_min`` nor ``speed_kmh``.
        min_coverage: Least share of an anchor's length that the selected edges must cover; an anchor with less
            is reported and skipped.
        node_ids: Ids of new nodes: ``"next"`` continues after the largest id of the graph, ``"coordinates"``
            packs the coordinates as :func:`relabel_urban_graph` with ``by="coordinates"`` does.
        edge_types: Edit only edges whose ``type`` is one of these, and attach added lines only to their nodes,
            for example ``["walk"]`` in an intermodal graph, so that a closed street does not remove the transit
            edges drawn along it.
        crossings: ``"split"`` makes junctions where added lines cross the network, as described above. ``"ignore"``
            binds only the ends, by distance alone, without levels, warnings and ``edits.nodes``.
        barriers: Water, railways, buildings and other places that a line on the ground should not cross; a line that
            does gets a warning. A bare shapely geometry is in EPSG:4326.
        separate_highways: Values of ``highway`` that other streets do not cross at the same level.

    Returns:
        Pair ``(changes, report)``. ``changes`` is applied with :func:`apply_urban_graph_changes`. ``report`` is a
        GeoDataFrame in the CRS of the graph with a row per place: ``kind`` (``"add"``, ``"remove"``, ``"update"`` or
        ``"node"``), ``edit`` (its index), ``reason``, ``coverage`` (the share of the line covered by the graph),
        ``severity`` (``"skipped"``: not applied, ``"warning"``: applied, to be checked, ``"info"``), ``other`` and
        ``other_kind`` (the label of the edge or the added line it meets), ``options`` (what can be done) and
        ``geometry`` (the place).

    Raises:
        ValueError: If the graph CRS is missing or geographic, the parameters are out of range, or a new node id
            is already in the graph.
        KeyError: If ``edge_types`` is given and the edges have no ``type`` column.

    Examples:
        >>> import iduedu
        >>> import geopandas as gpd
        >>> from shapely.geometry import LineString
        >>> walk = iduedu.load_example("walk")
        >>> ends = [(345009, 6647144), (344970, 6647131)]  # metres, across the water
        >>> bridge = gpd.GeoDataFrame({"bridge": ["yes"]}, geometry=[LineString(ends)], crs=walk.crs)
        >>> changes, report = iduedu.resolve_graph_edits(walk, iduedu.GraphEdits(add=bridge), speed_kmh=5)
        >>> after = iduedu.apply_urban_graph_changes(walk, changes)
        >>> print(len(after.edges_gdf) - len(walk.edges_gdf), "more edges,", len(report), "places to check")
        1 more edges, 0 places to check
    """
    crs = projected_crs(graph, "resolve_graph_edits", required=True)
    if tolerance <= 0:
        raise ValueError(f"tolerance must be > 0, got {tolerance}")
    if speed_kmh is not None and speed_kmh <= 0:
        raise ValueError(f"speed_kmh must be > 0 or None, got {speed_kmh}")
    if not 0 < min_coverage <= 1:
        raise ValueError(f"min_coverage must be in (0, 1], got {min_coverage}")
    if node_ids not in ("next", "coordinates"):
        raise ValueError(f"node_ids must be 'next' or 'coordinates', got {node_ids!r}")

    if edge_types is not None and "type" not in graph.edges_gdf.columns:
        raise KeyError("edge_types needs a 'type' column in edges_gdf")
    if crossings not in ("split", "ignore"):
        raise ValueError(f"crossings must be 'split' or 'ignore', got {crossings!r}")
    if crossings == "ignore" and edits.nodes is not None:
        raise ValueError("nodes require crossings='split'")
    resolver = _Resolver(graph, crs, tolerance, speed_kmh, min_coverage, node_ids, edge_types)
    return resolver.run(edits, crossings, barriers, separate_highways)


class _Resolver:  # pylint: disable=too-many-instance-attributes
    def __init__(self, graph, crs, tolerance, speed_kmh, min_coverage, node_ids, edge_types):
        self.graph = graph
        self.crs = crs
        self.tolerance = tolerance
        self.speed_kmh = speed_kmh
        self.min_coverage = min_coverage
        self.node_ids = node_ids
        self.edges = _in_crs(graph.edges_gdf, crs)
        self.nodes = _in_crs(graph.nodes_gdf, crs)
        self.geometry = self.edges.geometry.to_numpy()
        self.key_cols = ["u", "v", "k"] if graph.is_multigraph else ["u", "v"]
        self.direction_column = graph.edge_direction_column
        self.new_nodes = _NewNodes(max(_GRID, tolerance))
        self.cuts: dict[int, list[tuple[float, Any]]] = {}
        self.targets: dict[int, list[_Target]] = {}
        self.added: list[dict[str, Any]] = []
        self.report: list[dict[str, Any]] = []
        self.edge_types = None if edge_types is None else tuple(edge_types)
        self.u = self.edges["u"].to_numpy()
        self.v = self.edges["v"].to_numpy()
        self.node_geometry = self.nodes.geometry.to_numpy()
        self.add_sources = []

    @cached_property
    def edge_index(self):
        return self.edges.sindex

    @cached_property
    def node_index(self):
        return self.nodes.sindex

    def query(self, geometry, **kwargs) -> np.ndarray:
        positions = self.edge_index.query(geometry, **kwargs)
        if self.edge_types is None:
            return positions
        edge_positions = positions if positions.ndim == 1 else positions[1]
        allowed = self.edges["type"].array.take(edge_positions).isin(self.edge_types)
        return positions[allowed] if positions.ndim == 1 else positions[:, allowed]

    def incident(self, positions, *, restricted=False):
        """Find incident edge positions for the queried graph nodes."""
        if len(positions) == 0:
            return {}
        positions = np.unique(positions)
        index = self.query if restricted else self.edge_index.query
        nodes, edges = index(self.node_geometry[positions], predicate="dwithin", distance=_GRID)
        ids = self.nodes.index.to_numpy()[positions[nodes]]
        matches = (self.u[edges] == ids) | (self.v[edges] == ids)
        return _groups(positions[nodes[matches]], edges[matches])

    def issue(self, kind, edit, reason, geometry, severity="skipped", coverage=np.nan, other=None, other_kind=None):
        self.report.append(
            {
                "kind": kind,
                "edit": edit,
                "reason": reason,
                "coverage": coverage,
                "severity": severity,
                "other": other,
                "other_kind": other_kind,
                "options": _OPTIONS.get(reason, ()),
                "geometry": geometry,
            }
        )

    def run(self, edits, crossings, barriers, separate_highways):
        for kind in ("update", "remove"):
            table = getattr(edits, kind)
            if table is not None and len(table):
                self._anchors(kind, table.to_crs(self.crs))
        if crossings == "split":
            _Crossings(self, separate_highways).run(edits.add, edits.nodes, barriers)
        elif edits.add is not None:
            for label, row in edits.add.to_crs(self.crs).iterrows():
                self._add(label, row)
        changes = self._changes(deduplicate=crossings == "split")
        report = pd.DataFrame(self.report, columns=REPORT_COLUMNS, dtype=object)
        if not report.empty:
            order = np.empty(len(report), dtype=int)
            for kind in _KINDS:
                positions = np.flatnonzero(report["kind"].to_numpy() == kind)
                if len(positions):
                    table = getattr(edits, "nodes" if kind == "node" else kind)
                    order[positions] = table.index.get_indexer(report["edit"].iloc[positions].tolist())
            kind = pd.Categorical(report["kind"], categories=_KINDS, ordered=True)
            severity = pd.Categorical(report["severity"], categories=_SEVERITY, ordered=True)
            report = report.iloc[np.lexsort((order, kind.codes, severity.codes))].reset_index(drop=True)
        report["coverage"] = report["coverage"].astype(float)
        return changes, gpd.GeoDataFrame(report, geometry="geometry", crs=self.crs)

    def _anchors(self, kind, table):
        anchors = table.geometry.to_numpy()
        zones = shapely.buffer(anchors, self.tolerance, quad_segs=16)
        edits, positions = self.query(zones, predicate="intersects")
        overlaps = shapely.intersection(self.geometry[positions], zones[edits])
        intervals = _along_intervals(anchors, self.geometry, edits, positions, overlaps)
        for order, (label, row) in enumerate(zip(table.index, table.to_dict("records"))):
            values = None
            if kind == "update":
                values = {
                    key: val
                    for key, val in row.items()
                    if key not in (table.geometry.name, "direction") and not _missing(val)
                }
                if not values:
                    continue
            direction = row.get("direction", "both")
            self._anchor(
                kind,
                label,
                anchors[order],
                order,
                "both" if _missing(direction) else direction,
                values,
                intervals.get(order, ()),
            )

    def _anchor(self, kind, label, anchor, order, direction, values, intervals):
        tolerance = self.tolerance
        found = []
        covered = []
        for position, a_start, a_end, start, end, length in intervals:
            start = 0.0 if start < tolerance else start
            end = length if end > length - tolerance else end
            if end - start <= _GRID:
                continue
            if direction == "along" and a_end < a_start and self._one_way(position):
                continue
            found.append((position, _Target(order, start, end, a_end > a_start, direction, values), length))
            covered.append((min(a_start, a_end), max(a_start, a_end)))
        coverage = _union_length(covered) / anchor.length
        if coverage < self.min_coverage:
            reason = "no edges along the anchor" if not found else "anchor not covered by the graph"
            self.issue(kind, label, reason, anchor, coverage=round(coverage, 3))
            return
        for position, target, length in found:
            for distance in (target.start, target.end):
                if 0.0 < distance < length:
                    self.cut(position, distance)
            self.targets.setdefault(position, []).append(target)

    def _one_way(self, position: int) -> bool:
        if not self.graph.is_directed:
            return False
        if self.direction_column is None:
            return True
        return _flag(self.edges[self.direction_column].iat[position])

    def cut(self, position: int, distance: float, node=None) -> Any:
        edge = self.geometry[position]
        node = node if node is not None else self.new_nodes.at(edge.interpolate(distance))
        self.cuts.setdefault(position, []).append((distance, node))
        return node

    # --- added lines -------------------------------------------------------------------------------------------

    def _endpoint(self, point: Point) -> tuple[Any, Point]:
        tolerance = self.tolerance
        candidates = []
        new = self.new_nodes.near(point, tolerance)
        if new is not None:
            new_point = self.new_nodes.points[new.index]
            candidates.append((new_point.distance(point), new, new_point))
        nodes = self.nodes
        near_nodes = self.node_index.query(point, predicate="dwithin", distance=tolerance)
        if self.edge_types is not None:
            incident = self.incident(near_nodes, restricted=True)
            near_nodes = [position for position in near_nodes if position in incident]
        if len(near_nodes):
            distances = shapely.distance(self.node_geometry[near_nodes], point)
            best = near_nodes[int(np.argmin(distances))]
            candidates.append((float(distances.min()), nodes.index[best], self.node_geometry[best]))
        if candidates:
            _, node, node_point = min(candidates, key=lambda item: item[0])
            return node, node_point
        near_edges = self.query(point, predicate="dwithin", distance=tolerance)
        if len(near_edges):
            distances = shapely.distance(self.geometry[near_edges], point)
            nearest = near_edges[int(np.argmin(distances))]
            foot = self.geometry[nearest].interpolate(self.geometry[nearest].project(point))
            node = self.new_nodes.at(foot)
            for position in near_edges[distances <= distances.min() + _GRID]:  # also the reverse twin
                distance = self.geometry[position].project(foot)
                if 0.0 < distance < self.geometry[position].length:
                    self.cut(int(position), distance, node)
            return node, self.new_nodes.points[node.index]
        node = self.new_nodes.at(point)
        return node, point

    def _add(self, label, row: pd.Series) -> None:
        line: LineString = row.geometry
        coords = list(line.coords)
        attrs = {key: value for key, value in row.items() if key != "geometry" and not _missing(value)}
        speed = attrs.pop("speed_kmh", None) or self.speed_kmh
        if "time_min" not in attrs and speed is None:
            self.issue("add", label, "no time_min or speed", line)
            return
        u, u_point = self._endpoint(Point(coords[0]))
        v, v_point = self._endpoint(Point(coords[-1]))
        if _same_node(u, v):
            self.issue("add", label, "both ends at one node", line)
            return
        geometry = LineString([u_point.coords[0], *coords[1:-1], v_point.coords[0]])
        attrs.setdefault("length_meter", round(geometry.length, 3))
        if "time_min" not in attrs:
            attrs["time_min"] = round(attrs["length_meter"] / (speed * 1000.0 / 60.0), 3)
        oneway = bool(attrs.pop("oneway", False))
        if self.direction_column is not None:
            attrs[self.direction_column] = oneway
        self.added.append({**attrs, "u": u, "v": v, "geometry": geometry})
        self.add_sources.append((label, line))
        if self.graph.is_directed and self.direction_column is None and not oneway:
            self.added.append({**attrs, "u": v, "v": u, "geometry": geometry.reverse()})

            self.add_sources.append((label, line))

    def _legacy_additions(self):
        """Check the original graph for duplicate lines in distance-only mode."""
        used = self._existing_pairs()
        skipped, checked = set(), set()
        for row, (label, line) in zip(self.added, self.add_sources):
            if label in checked:
                continue  # The reverse arc was historically not checked.
            checked.add(label)
            pair = self._pair(row["u"], row["v"])
            if pair in used:
                skipped.add(label)
                self.issue("add", label, "edge already exists", line, other=used[pair], other_kind="edge")
        return [row for row, (label, _) in zip(self.added, self.add_sources) if label not in skipped]

    # --- output ------------------------------------------------------------------------------------------------

    def _changes(self, *, deduplicate) -> UrbanGraphChanges:
        deleted, updated, rows = [], [], []
        origins = []
        positions = sorted(self.cuts.keys() | self.targets.keys())
        columns = list(self.edges.columns)
        values = [self.edges[column].array.take(positions).tolist() for column in columns] if positions else []
        lengths = shapely.length(self.geometry[positions])
        for position, data, length in zip(positions, zip(*values), lengths):
            first_row = len(rows)
            edge_row = dict(zip(columns, data))
            targets = self.targets.get(position, [])
            if position not in self.cuts:
                halves = self._halves(edge_row, 0.0, length, targets)
                if halves is None:
                    continue
                if len(halves) == 1 and halves[0][0] == "same" and halves[0][1] is not None:
                    values = self._values(edge_row, float(edge_row["length_meter"]), halves[0][1])
                    updated.append({**{c: edge_row[c] for c in self.key_cols}, **values})
                    continue
                deleted.append({c: edge_row[c] for c in self.key_cols})
                rows.extend(self._rows(edge_row, edge_row["geometry"], edge_row["u"], edge_row["v"], 1.0, halves))
                origins.extend([position] * (len(rows) - first_row))
                continue
            deleted.append({c: edge_row[c] for c in self.key_cols})
            pieces = self._pieces(position, edge_row, length, snap=deduplicate)
            for start, end, u, v, geometry in pieces:
                share = (end - start) / length
                halves = self._halves(edge_row, start, end, targets) if targets else None
                if halves is None:
                    rows.append(
                        {
                            **edge_row,
                            "u": u,
                            "v": v,
                            "geometry": geometry,
                            "length_meter": round(float(edge_row["length_meter"]) * share, 3),
                            "time_min": round(float(edge_row["time_min"]) * share, 3),
                        }
                    )
                else:
                    rows.extend(self._rows(edge_row, geometry, u, v, share, halves))
            origins.extend([position] * (len(rows) - first_row))
        additions = self.added
        if not self.graph.is_multigraph and additions:
            additions = self._unique_additions(rows, origins, deleted) if deduplicate else self._legacy_additions()
        rows.extend(additions)
        return self._assemble(deleted, updated, rows)

    def _pieces(self, position, edge_row, length, *, snap):
        edge = self.geometry[position]
        cuts = sorted(self.cuts.get(position, []), key=lambda cut: cut[0])
        points = [(0.0, edge_row["u"])]
        for distance, node in cuts:
            if distance - points[-1][0] > _GRID and not _same_node(node, points[-1][1]):
                points.append((distance, node))
        if len(points) > 1 and length - points[-1][0] <= _GRID:
            points.pop()
        points.append((length, edge_row["v"]))
        distances, nodes = zip(*points)
        coordinates = [self.new_nodes.xy[node.index] if snap and isinstance(node, _NewNode) else None for node in nodes]
        geometries = _split_lines(edge, distances, coordinates)
        return zip(distances, distances[1:], nodes, nodes[1:], geometries)

    def _halves(self, edge_row: dict, start: float, end: float, targets: list[_Target]):
        """State of the part ``start .. end`` of an edge: None when untouched, else a list of
        ``(orientation, values)`` with orientation ``"same"`` (one row as the edge, two-way rows stay two-way),
        ``"forward"`` or ``"backward"`` (one-way rows), and values None for a removed part."""
        covering = sorted(
            (t for t in targets if t.start <= start + _GRID and t.end >= end - _GRID), key=lambda t: t.order
        )
        if not covering:
            return None
        directed = self.graph.is_directed
        two_way = directed and self.direction_column is not None and not _flag(edge_row[self.direction_column])

        def state(forward: bool) -> dict[str, Any] | None:
            values: dict[str, Any] = {}
            for target in covering:
                if directed and target.direction == "along" and target.along != forward:
                    continue
                if target.values is None:
                    return None
                values = {**values, **target.values}
            return values

        if not two_way:
            values = state(True)
            if values == {}:
                return None
            return [("same", values)] if values is not None else []
        forward, backward = state(True), state(False)
        if forward == backward:
            if forward == {}:
                return None
            return [("same", forward)] if forward is not None else []
        return [(side, values) for side, values in (("forward", forward), ("backward", backward)) if values is not None]

    def _values(self, edge_row: dict, length: float, values: dict[str, Any]) -> dict[str, Any]:
        values = dict(values)
        speed = values.pop("speed_kmh", None)
        if speed is not None and "time_min" not in values:
            values["time_min"] = round(length / (float(speed) * 1000.0 / 60.0), 3)
            if "speed_mpm" in edge_row:
                values["speed_mpm"] = round(float(speed) * 1000.0 / 60.0, 3)
        return values

    def _rows(self, edge_row: dict, geometry, u, v, share: float, halves) -> list[dict[str, Any]]:
        base = dict(edge_row)
        base["length_meter"] = round(float(edge_row["length_meter"]) * share, 3)
        base["time_min"] = round(float(edge_row["time_min"]) * share, 3)
        rows = []
        for orientation, values in halves:
            row = {**base, **self._values(edge_row, base["length_meter"], values), "geometry": geometry}
            if orientation == "same":
                rows.append({**row, "u": u, "v": v})
            elif orientation == "forward":
                rows.append({**row, "u": u, "v": v, self.direction_column: True})
            else:
                rows.append({**row, "u": v, "v": u, "geometry": geometry.reverse(), self.direction_column: True})
        return rows

    def _assemble(self, deleted, updated, rows) -> UrbanGraphChanges:
        graph = self.graph
        ids = self._node_ids()

        def final(node):
            return ids[node.index] if isinstance(node, _NewNode) else node

        new_nodes = None
        used = sorted(
            self.new_nodes.attributes.keys()
            | {node.index for row in rows for node in (row["u"], row["v"]) if isinstance(node, _NewNode)}
        )
        if used:
            new_nodes = gpd.GeoDataFrame(
                [{**self.new_nodes.attributes.get(i, {}), "geometry": self.new_nodes.points[i]} for i in used],
                geometry="geometry",
                index=pd.Index([ids[i] for i in used], name=graph.nodes_gdf.index.name),
                crs=self.crs,
            )
            new_nodes = _in_crs(new_nodes, graph.nodes_gdf.crs or self.crs)
        new_edges = None
        if rows:
            new_edges = gpd.GeoDataFrame(rows, geometry="geometry", crs=self.crs)
            new_edges["u"] = new_edges["u"].map(final)
            new_edges["v"] = new_edges["v"].map(final)
            if graph.is_multigraph:
                new_edges["k"] = self._keys(new_edges, deleted)
            input_columns = _INPUT_ONLY.intersection(new_edges.columns)
            if input_columns:
                new_edges = new_edges.drop(columns=list(input_columns))
            new_edges = _in_crs(new_edges, graph.edges_gdf.crs or self.crs)
        updates = None
        if updated:
            updates = pd.DataFrame(updated).drop(columns=list(_INPUT_ONLY), errors="ignore")
        return UrbanGraphChanges(
            nodes_gdf=new_nodes,
            edges_gdf=new_edges,
            edges_to_delete=pd.DataFrame(deleted, columns=self.key_cols).drop_duplicates(),
            edges_to_update=updates,
            is_multigraph=graph.is_multigraph,
            is_directed=graph.is_directed,
        )

    def _node_ids(self) -> list[Any]:
        count = len(self.new_nodes.points)
        if not count:
            return []
        existing = self.graph.nodes_gdf.index
        if self.node_ids == "coordinates":
            ids = coordinate_node_ids(gpd.GeoSeries(self.new_nodes.points, crs=self.crs)).tolist()
        else:
            if len(existing) and not pd.api.types.is_integer_dtype(existing):
                raise ValueError("node_ids='next' needs integer node ids; use node_ids='coordinates'")
            start = int(existing.max()) + 1 if len(existing) else 0
            return list(range(start, start + count))
        clash = existing.intersection(pd.Index(ids))
        if len(clash) or len(set(ids)) < count:
            raise ValueError(f"New node ids collide with the graph or each other: {clash[:10].tolist()}")
        return ids

    def _pair(self, u, v):
        return (u, v) if self.graph.is_directed else frozenset((u, v))

    def _existing_pairs(self):
        sources = {row["u"] for row in self.added if not isinstance(row["u"], _NewNode)}
        if not self.graph.is_directed:
            sources.update(row["v"] for row in self.added if not isinstance(row["v"], _NewNode))
        positions = np.flatnonzero(np.isin(self.u, list(sources))) if sources else []
        return {self._pair(self.u[p], self.v[p]): self.edges.index[p] for p in positions}

    def _unique_additions(self, rows, origins, deleted):
        used = self._existing_pairs()
        for row in deleted:
            used.pop(self._pair(row["u"], row["v"]), None)
        for row, origin in zip(rows, origins):
            used[self._pair(row["u"], row["v"])] = self.edges.index[origin]
        accepted = []
        seen = {}
        reported = set()
        for row, (label, line) in zip(self.added, self.add_sources):
            pair = self._pair(row["u"], row["v"])
            if pair in used or pair in seen:
                issue = (label, pair)
                if issue not in reported:
                    other = seen.get(pair, used.get(pair))
                    self.issue(
                        "add",
                        label,
                        "edge already exists",
                        line,
                        other=other,
                        other_kind="add" if pair in seen else "edge",
                    )
                    reported.add(issue)
                continue
            seen[pair] = label
            accepted.append(row)
        return accepted

    def _keys(self, new_edges: gpd.GeoDataFrame, deleted: list[dict[str, Any]]) -> list[int]:
        positions = np.flatnonzero(np.isin(self.u, new_edges["u"].unique()))
        kept = self.edges["k"].array.take(positions)
        used = set(zip(self.u[positions], self.v[positions], kept))
        used.difference_update((row["u"], row["v"], row["k"]) for row in deleted)
        keys = []
        initial = new_edges["k"] if "k" in new_edges.columns else pd.Series(0, index=new_edges.index)
        for u, v, k in zip(new_edges["u"], new_edges["v"], initial.fillna(0).astype(int)):
            while (u, v, k) in used:
                k += 1
            used.add((u, v, k))
            keys.append(k)
        return keys


def _same_node(a, b) -> bool:
    if isinstance(a, _NewNode) or isinstance(b, _NewNode):
        return a == b
    return bool(a == b)


def _in_crs(gdf: gpd.GeoDataFrame, crs) -> gpd.GeoDataFrame:
    if gdf.crs is None:
        return gdf.set_crs(crs)
    return gdf if gdf.crs == crs else gdf.to_crs(crs)


def _flag(value) -> bool:
    """One-way flag of an edge; a missing value means two-way."""
    return False if _missing(value) else bool(value)
