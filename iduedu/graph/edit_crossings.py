"""Spatial binding of explicit nodes, added ends and crossings."""

from collections import defaultdict
from dataclasses import dataclass, field
from math import hypot

import numpy as np
import pandas as pd
import shapely
from shapely.geometry import LineString

from iduedu.graph.graph_inputs import geometries_in_crs

_GRID = 1e-3  # Coincidence threshold in graph CRS units.
_SNAP = 1.0  # A crossing this close to a node uses it; a longer move would bend the drawn line.


def _missing(value):
    return value is None or (pd.api.types.is_scalar(value) and bool(pd.isna(value)))


def _level(layer=None, bridge=None, tunnel=None):
    try:
        number = float(layer)
    except (TypeError, ValueError):
        number = 0
    if np.isfinite(number) and number:
        return number
    if not _missing(bridge) and bridge not in ("no", False):
        return 1
    if not _missing(tunnel) and tunnel not in ("no", False, "building_passage"):
        return -1
    return 0


def _groups(keys, values):
    groups = defaultdict(list)
    for key, value in zip(keys, values):
        groups[int(key)].append(int(value))
    return groups


def _parts(geometry, kind):
    geometry_kind = shapely.get_type_id(geometry)
    if geometry_kind == kind:
        if not shapely.is_empty(geometry):
            yield geometry
    elif geometry_kind >= 4:
        for part in geometry.geoms:
            yield from _parts(part, kind)


def _along_intervals(anchors, edges, anchor_ids, edge_ids, overlaps, *, edge_distances=True):
    """Locate along-going portions, comparing distances on both lines."""
    types = shapely.get_type_id(overlaps)
    simple = np.flatnonzero(types == 1)
    parts = list(overlaps[simple])
    locations = simple.tolist()
    for index in np.flatnonzero(types >= 4):
        for part in _parts(overlaps[index], 1):
            parts.append(part)
            locations.append(index)
    if not parts:
        return {}
    anchor_ids = anchor_ids[locations]
    edge_ids = edge_ids[locations]
    edge, anchor = edges[edge_ids], anchors[anchor_ids]
    first = shapely.get_point(parts, 0)
    last = shapely.get_point(parts, -1)
    groups = defaultdict(list)
    if not edge_distances:
        a = shapely.line_locate_point(anchor, first)
        b = shapely.line_locate_point(anchor, last)
        lengths = shapely.length(parts)
        valid = (np.abs(b - a) >= 0.5 * lengths) & (lengths > _GRID)
        for i, j, x, y in zip(anchor_ids[valid], edge_ids[valid], a[valid], b[valid]):
            groups[i].append((int(j), min(x, y), max(x, y)))
        return groups

    start = shapely.line_locate_point(edge, first)
    end = shapely.line_locate_point(edge, last)
    start, end = np.minimum(start, end), np.maximum(start, end)
    a = shapely.line_locate_point(anchor, shapely.line_interpolate_point(edge, start))
    b = shapely.line_locate_point(anchor, shapely.line_interpolate_point(edge, end))
    valid = (np.abs(b - a) >= 0.5 * (end - start)) & (end - start > _GRID)
    anchor_ids, edge_ids, edge, anchor, a, b = (column[valid] for column in (anchor_ids, edge_ids, edge, anchor, a, b))
    start = shapely.line_locate_point(edge, shapely.line_interpolate_point(anchor, a))
    end = shapely.line_locate_point(edge, shapely.line_interpolate_point(anchor, b))
    for i, j, x, y, s, t, length in zip(
        anchor_ids, edge_ids, a, b, np.minimum(start, end), np.maximum(start, end), shapely.length(edge)
    ):
        groups[i].append((int(j), x, y, s, t, length))
    return groups


def _crossing_points(intersections):
    for intersection in intersections:
        kind = shapely.get_type_id(intersection)
        if kind == 0:
            yield (intersection,)
        elif kind == 1 and not shapely.is_empty(intersection):
            yield (shapely.get_point(intersection, 0), shapely.get_point(intersection, -1))
        else:
            yield tuple(_parts(intersection, 0)) + tuple(
                point
                for part in _parts(intersection, 1)
                for point in (shapely.get_point(part, 0), shapely.get_point(part, -1))
            )


@dataclass(slots=True)
class _Addition:  # pylint: disable=too-many-instance-attributes
    label: object
    original: LineString
    attrs: dict
    speed: float | None
    level: float
    major: bool
    geometry: LineString = None
    ends: list = field(default_factory=list)
    junctions: list = field(default_factory=list)


@dataclass(slots=True)
class _Place:
    """A candidate for binding an endpoint or explicit node."""

    distance: float
    kind: str
    index: object
    point: object
    allowed: bool = True
    position: float = 0


class _Crossings:  # pylint: disable=too-many-instance-attributes,too-few-public-methods
    def __init__(self, resolver, separate_highways):
        self.resolver = resolver
        self.tolerance = resolver.tolerance
        self.highways = frozenset(separate_highways)
        self.lines = []
        self.edge_columns = {
            name: resolver.edges[name].array
            for name in ("layer", "bridge", "tunnel", "highway")
            if name in resolver.edges
        }
        self.levels = {}
        self.majors = {}
        self.graph_points = {}
        self.graph_xy = {}
        self.given = {}
        self.given_tree = shapely.STRtree([])
        self.given_nodes = []
        self.given_joins = []
        self.floating = {}
        self.graph_cuts = defaultdict(list)

    def run(self, add, nodes, barriers):
        if add is not None:
            self._read_lines(add.to_crs(self.resolver.crs))
        if not self.lines and (nodes is None or nodes.empty):
            return
        original = np.asarray([line.original for line in self.lines], dtype=object)
        if nodes is not None and not nodes.empty:
            self._explicit_nodes(nodes.to_crs(self.resolver.crs), original)
        if not self.lines:
            self._isolated(set())
            return
        self._ends(original)
        final = np.asarray([line.geometry for line in self.lines], dtype=object)
        self._forced_junctions(original, final)
        self._crossings(final)
        self._line_warnings(final, barriers)
        self._emit()

    def _read_lines(self, table):
        for label, row in zip(table.index, table.to_dict("records")):
            geometry = row.pop(table.geometry.name)
            attrs = {key: value for key, value in row.items() if not _missing(value)}
            speed = attrs.pop("speed_kmh", None) or self.resolver.speed_kmh
            if "time_min" not in attrs and speed is None:
                self.resolver.issue("add", label, "no time_min or speed", geometry)
                continue
            level = _level(attrs.get("layer"), attrs.get("bridge"), attrs.get("tunnel"))
            self.lines.append(_Addition(label, geometry, attrs, speed, level, self._major(attrs.get("highway"))))

    def _major(self, highway):
        return isinstance(highway, str) and highway in self.highways

    def _load_tags(self, edges):
        positions = sorted(set(edges).difference(self.levels))
        if not positions:
            return
        tags = {name: values.take(positions).tolist() for name, values in self.edge_columns.items()}
        empty = [None] * len(positions)
        self.levels.update(
            zip(positions, map(_level, tags.get("layer", empty), tags.get("bridge", empty), tags.get("tunnel", empty)))
        )
        self.majors.update(zip(positions, map(self._major, tags.get("highway", empty))))

    def _edge_level(self, edge):
        if edge not in self.levels:
            self._load_tags([edge])
        return self.levels[edge]

    def _point(self, node):
        if node in self.graph_points:
            return self.graph_points[node]
        return self.resolver.new_nodes.points[node.index]

    def _xy(self, node):
        if node in self.graph_xy:
            return self.graph_xy[node]
        return self.resolver.new_nodes.xy[node.index]

    def _load_graph_nodes(self, edges):
        resolver = self.resolver
        ids = set(resolver.u[edges]) | set(resolver.v[edges])
        ids = list(ids.difference(self.graph_points))
        points = resolver.node_geometry[resolver.nodes.index.get_indexer(ids)]
        self.graph_points.update(zip(ids, points))
        self.graph_xy.update(zip(ids, map(tuple, shapely.get_coordinates(points))))

    def _node_candidates(self, points, levels=None):
        resolver = self.resolver
        sources, positions = resolver.node_index.query(points, predicate="dwithin", distance=self.tolerance)
        distances = shapely.distance(points[sources], resolver.node_geometry[positions])
        incident = resolver.incident(positions, restricted=True) if resolver.edge_types is not None else {}
        all_incident = resolver.incident(positions) if levels is not None and len(positions) else {}
        self._load_tags(edge for edges in all_incident.values() for edge in edges)
        groups = defaultdict(list)
        graph_ids = resolver.nodes.index.to_numpy()
        for source, position, distance, xy in zip(
            sources, positions, distances, shapely.get_coordinates(resolver.node_geometry[positions])
        ):
            if resolver.edge_types is not None and position not in incident:
                continue
            node = graph_ids[position]
            self.graph_points[node] = resolver.node_geometry[position]
            self.graph_xy[node] = tuple(xy)
            edges = all_incident.get(position, ())
            allowed = (
                levels is None
                or len(edges) == 1
                or any(self._edge_level(edge) in (levels[source], 0) for edge in incident.get(position, edges))
            )
            groups[source].append(_Place(distance, "node", node, self.graph_points[node], allowed))
        return groups

    def _edge_candidates(self, points, radius, levels=None):
        resolver = self.resolver
        sources, edges = resolver.query(points, predicate="dwithin", distance=radius)
        if levels is not None:
            self._load_tags(edges)
        geometries = resolver.geometry[edges]
        feet = shapely.line_locate_point(geometries, points[sources])
        projected = shapely.line_interpolate_point(geometries, feet)
        distances = shapely.distance(projected, points[sources])
        groups = defaultdict(list)
        for source, edge, foot, point, distance in zip(sources, edges, feet, projected, distances):
            allowed = levels is None or self._edge_level(edge) in (levels[source], 0)
            groups[source].append(_Place(distance, "edge", int(edge), point, allowed, foot))
        return groups

    def _line_candidates(self, points, lines, tree, owners=None):
        sources, targets = tree.query(points, predicate="dwithin", distance=self.tolerance)
        if owners is not None:
            keep = owners[sources] != targets
            sources, targets = sources[keep], targets[keep]
        geometries = lines[targets]
        distances = shapely.line_locate_point(geometries, points[sources])
        keep = (distances > _GRID) & (distances < shapely.length(geometries) - _GRID)
        sources, targets, geometries, distances = (column[keep] for column in (sources, targets, geometries, distances))
        feet = shapely.line_interpolate_point(geometries, distances)
        offsets = shapely.distance(feet, points[sources])
        groups = defaultdict(list)
        for source, target, distance, foot, offset in zip(sources, targets, distances, feet, offsets):
            allowed = owners is None or self.lines[target].level in (self.lines[owners[source]].level, 0)
            groups[source].append(_Place(offset, "add", int(target), foot, allowed, distance))
        return groups

    def _intersections(self, lines):
        left, right = self.resolver.query(lines, predicate="intersects")
        self._load_tags(right)
        self._load_graph_nodes(right)
        crosses = shapely.intersection(lines[left], self.resolver.geometry[right])
        for i, j, points in zip(left, right, _crossing_points(crosses)):
            for point in points:
                yield int(i), "edge", int(j), point
        left, right = shapely.STRtree(lines).query(lines, predicate="intersects")
        distinct = left < right
        left, right = left[distinct], right[distinct]
        crosses = shapely.intersection(lines[left], lines[right])
        for i, j, points in zip(left, right, _crossing_points(crosses)):
            for point in points:
                yield int(i), "add", int(j), point

    def _explicit_nodes(self, table, original):
        points = table.geometry.to_numpy()
        nearby = self._node_candidates(points)
        pending = np.array([i for i in range(len(points)) if not nearby[i]], dtype=int)
        edge_candidates = self._edge_candidates(points[pending], self.tolerance)
        line_tree = shapely.STRtree(original)
        line_candidates = self._line_candidates(points[pending], original, line_tree)
        fallback = {i: edge_candidates[j] + line_candidates[j] for j, i in enumerate(pending)}
        crossings = list(self._intersections(original)) if len(pending) and len(original) else []
        crossing_points = [event[-1] for event in crossings]
        sources, targets = shapely.STRtree(crossing_points).query(
            points[pending], predicate="dwithin", distance=self.tolerance
        )
        near_crossings = _groups(pending[sources], targets)
        seen = {}
        sources, targets = shapely.STRtree(points).query(points, predicate="dwithin", distance=_GRID)
        earlier = sources > targets
        duplicates = _groups(sources[earlier], targets[earlier])
        for i, (label, attrs) in enumerate(zip(table.index, table.to_dict("records"))):
            point = attrs.pop(table.geometry.name)
            if duplicates[i]:
                seen[i] = seen[min(duplicates[i])]
                continue
            if nearby[i]:
                place = min(nearby[i], key=lambda candidate: candidate.distance)
                node = place.index
                self.resolver.issue("node", label, "joined to a node", place.point, "info")
            elif near_crossings[i]:
                best = min(near_crossings[i], key=lambda j, origin=point: origin.distance(crossing_points[j]))
                junction = crossing_points[best]
                node = self.resolver.new_nodes.at(junction)
                self.resolver.new_nodes.attributes.setdefault(node.index, attrs)
                self.given_joins.append((node, junction, "crossing", None))
            elif fallback[i]:
                place = min(fallback[i], key=lambda candidate: (candidate.distance, candidate.kind != "edge"))
                node = self.resolver.new_nodes.at(place.point)
                self.resolver.new_nodes.attributes.setdefault(node.index, attrs)
                if place.kind == "edge":
                    self._cut_twins(place, fallback[i], node, force=True)
                else:
                    self.given_joins.append((node, place.point, "add", place.index))
            else:
                node = self.resolver.new_nodes.at(point)
                self.resolver.new_nodes.attributes.setdefault(node.index, attrs)
                self.floating.setdefault(node, (label, point))
            seen[i] = node
            self.given.setdefault(node, self._point(node))
        self.given_nodes = list(self.given)
        self.given_tree = shapely.STRtree(list(self.given.values()))

    def _ends(self, original):
        points = shapely.get_point(np.repeat(original, 2), np.tile([0, -1], len(original)))
        owners = np.repeat(np.arange(len(original)), 2)
        levels = [self.lines[i].level for i in owners]
        nodes = self._node_candidates(points, levels)
        edges = self._edge_candidates(points, self.tolerance, levels)
        added = self._line_candidates(points, original, shapely.STRtree(original), owners)
        sources, targets = self.given_tree.query(points, predicate="dwithin", distance=self.tolerance)
        for source, target in zip(sources, targets):
            node = self.given_nodes[target]
            point = self.given[node]
            nodes[source].append(_Place(points[source].distance(point), "given", node, point))

        # Decide against the same geometries for all ends, then apply the decisions.
        choices = []
        for i, point in enumerate(points):
            line = self.lines[owners[i]]
            candidates = nodes[i] + edges[i] + added[i]
            allowed_nodes = [place for place in nodes[i] if place.allowed]
            allowed = [place for place in candidates if place.allowed]
            best = min(allowed_nodes or allowed, key=self._place_key, default=None)
            if best is not None:
                self._ambiguity(line, point, best, allowed)
            choices.append((best, candidates))

        # Bind physical splits first so free ends can attach to these or to one another.
        ends = [None] * len(points)
        self._load_graph_nodes([place.index for place, _ in choices if place is not None and place.kind == "edge"])
        for i, (place, _) in enumerate(choices):
            if place is not None:
                ends[i] = self._bind_end(place, edges[i])
        free = [i for i, end in enumerate(ends) if end is None]
        misses = []
        for i in free:
            _, candidates = choices[i]
            point, level = points[i], levels[i]
            existing = self.resolver.new_nodes.near(point, self.tolerance, level)
            if existing is None:
                line = self.lines[owners[i]]
                if candidates:
                    self._end_issue(line, point, "end at another level", min(candidates, key=self._place_key))
                misses.append(i)
            ends[i] = (existing or self.resolver.new_nodes.at(point, level), existing is not None)
        self._near_misses(points, owners, levels, misses)
        for i, line in enumerate(self.lines):
            line.ends = ends[2 * i : 2 * i + 2]
            coords = list(line.original.coords)
            coords[0] = (*self._xy(line.ends[0][0]), *coords[0][2:])
            coords[-1] = (*self._xy(line.ends[1][0]), *coords[-1][2:])
            line.geometry = LineString(coords)

    def _near_misses(self, points, owners, levels, misses):
        if not misses:
            return
        points = points[misses]
        sources, edges = self.resolver.query(points, predicate="dwithin", distance=3 * self.tolerance)
        self._load_tags(edges)
        offsets = shapely.distance(points[sources], self.resolver.geometry[edges])
        nearest = {}
        for source, edge, distance in zip(sources, edges, offsets):
            original = misses[source]
            if self.levels[edge] in (levels[original], 0) and distance < nearest.get(source, (np.inf,))[0]:
                nearest[source] = (distance, edge)
        for source, (_, edge) in nearest.items():
            line = self.lines[owners[misses[source]]]
            self.resolver.issue(
                "add",
                line.label,
                "end near an edge",
                points[source],
                "warning",
                other=self.resolver.edges.index[edge],
                other_kind="edge",
            )

    @staticmethod
    def _place_key(place):
        return place.distance, place.kind == "add"

    def _bind_end(self, place, candidates):
        if place.kind in ("node", "given"):
            return place.index, True
        if place.kind == "edge":
            node = self._endpoint_edge_node(place)
            self._cut_twins(place, candidates, node)
        else:
            target = self.lines[place.index]
            node = self.resolver.new_nodes.at(place.point, target.level)
            target.junctions.append((place.point, node))
        return node, True

    def _end_issue(self, line, point, reason, place):
        other, kind = self._other(place.kind, place.index)
        self.resolver.issue("add", line.label, reason, point, "warning", other=other, other_kind=kind)

    def _other(self, kind, index):
        if kind == "edge":
            return self.resolver.edges.index[index], kind
        if kind == "add":
            return self.lines[index].label, kind
        return None, None

    def _edge_ends(self, edge):
        return self.resolver.u[edge], self.resolver.v[edge]

    def _ambiguity(self, line, point, best, allowed):
        for place in sorted(allowed, key=self._place_key):
            if place is best or place.distance > best.distance + 0.25 * self.tolerance:
                continue
            if place.kind == "edge":
                if best.kind in ("node", "given") and best.index in self._edge_ends(place.index):
                    continue
                if best.kind == "edge" and (
                    best.point.distance(place.point) <= _GRID
                    or set(self._edge_ends(place.index)).intersection(self._edge_ends(best.index))
                ):
                    continue
            if place.kind == "add":
                continue
            if place.point.distance(best.point) > _GRID:
                self._end_issue(line, point, "end between two places", place)
                break

    def _near_edge_node(self, edge, xy):
        nodes = (*self._edge_ends(edge), *(node for _, node in self.resolver.cuts.get(edge, ())))
        return min(((self._offset(node, xy), node) for node in nodes), key=lambda item: item[0])

    def _offset(self, node, xy):
        x, y = self._xy(node)
        return hypot(x - xy[0], y - xy[1])

    def _endpoint_edge_node(self, place):
        u, v = self._edge_ends(place.index)
        if place.position <= _GRID:
            return u
        if place.position >= self.resolver.geometry[place.index].length - _GRID:
            return v
        for distance, node in self.resolver.cuts.get(place.index, ()):
            if abs(distance - place.position) <= _GRID:
                return node
        return self.resolver.new_nodes.at(place.point, self._edge_level(place.index))

    def _cut_twins(self, place, candidates, node, *, force=False):
        self._cut_edge(place.index, place.point, node, place.position)
        ends = self._edge_ends(place.index)
        edge = self.resolver.geometry[place.index]
        for other in candidates:
            if other.kind != "edge" or other.index == place.index or not (force or other.allowed):
                continue
            if self._edge_ends(other.index) == ends[::-1] and edge.equals(self.resolver.geometry[other.index]):
                self._cut_edge(other.index, place.point, node, other.position)

    def _cut_edge(self, edge, point, node, distance=None, length=None):
        if node in self._edge_ends(edge) or node in self.graph_cuts[edge]:
            return
        geometry = self.resolver.geometry[edge]
        if distance is None:
            distance = shapely.line_locate_point(geometry, point)
        length = geometry.length if length is None else length
        if _GRID < distance < length - _GRID:
            self.resolver.cut(edge, distance, node)
            self.graph_cuts[edge].append(node)

    def _forced_junctions(self, original, lines):
        if not self.given:
            return
        tree = shapely.STRtree(lines)
        points = np.asarray(list(self.given.values()), dtype=object)
        left, right = tree.query(points, predicate="dwithin", distance=self.tolerance)
        feet = shapely.line_locate_point(lines[right], points[left])
        lengths = shapely.length(lines[right])
        for i, j, foot, length in zip(left, right, feet, lengths):
            node = self.given_nodes[i]
            # Existing nodes force junctions on passing lines. Other explicit nodes
            # join a line at their placement or at an intersection handled below.
            if node in self.graph_points and _GRID < foot < length - _GRID:
                self.lines[j].junctions.append((points[i], node))
        crossings = []
        for node, point, kind, index in self.given_joins:
            if kind == "add":
                self.lines[index].junctions.append((point, node))
            else:
                crossings.append((node, point))
        if crossings:
            locations = [point for _, point in crossings]
            sources, targets = shapely.STRtree(original).query(locations, predicate="dwithin", distance=_GRID)
            for i, j in zip(sources, targets):
                node, point = crossings[i]
                self.lines[j].junctions.append((point, node))
            sources, edges = self.resolver.query(locations, predicate="dwithin", distance=_GRID)
            for i, edge in zip(sources, edges):
                node, point = crossings[i]
                self._cut_edge(int(edge), point, node)

    def _crossings(self, final):
        events = list(self._intersections(final))
        if not events:
            return
        points = [event[-1] for event in events]
        coords = shapely.get_coordinates(points)
        forced_nodes = self._nearest_given(points)
        graph_events = [i for i, event in enumerate(events) if event[1] == "edge"]
        edges = [events[i][2] for i in graph_events]
        geometries = self.resolver.geometry[edges]
        distances = dict(
            zip(
                graph_events,
                zip(
                    shapely.line_locate_point(geometries, [points[i] for i in graph_events]), shapely.length(geometries)
                ),
            )
        )
        clusters = defaultdict(list)
        for index, ((i, kind, j, point), xy, forced) in enumerate(zip(events, coords, forced_nodes)):
            line = self.lines[i]
            other = self.lines[j] if kind == "add" else None
            if forced is None:
                if self._at_bound_end(line, xy) or (other is not None and self._at_bound_end(other, xy)):
                    continue
                if self._separated(line, kind, j, point, other):
                    continue
            key = (i, round(xy[0] / _GRID), round(xy[1] / _GRID))
            clusters[key].append((index, forced))

        for group in clusters.values():
            first, _ = group[0]
            i, _, _, point = events[first]
            xy = coords[first]
            line = self.lines[i]
            node = next((forced for _, forced in group if forced is not None), None)
            if node is None:
                candidates = [self._near_edge_node(events[k][2], xy) for k, _ in group if k in distances]
                if candidates:
                    distance, candidate = min(candidates, key=lambda item: item[0])
                    if distance <= min(self.tolerance, _SNAP):
                        node = candidate
                else:
                    for k, _ in group:
                        node = self._line_end_node(line, self.lines[events[k][2]], xy)
                        if node is not None:
                            break
                if node is None:
                    node = self.resolver.new_nodes.at(point, line.level, xy)
            line.junctions.append((point, node))
            for index, _ in group:
                _, kind, j, place = events[index]
                if kind == "edge":
                    self._cut_edge(j, place, node, *distances[index])
                else:
                    self.lines[j].junctions.append((place, node))

    def _at_bound_end(self, line, xy):
        return any(bound and self._offset(node, xy) <= _GRID for node, bound in line.ends)

    def _nearest_given(self, points):
        nearest = [None] * len(points)
        if self.given:
            indices = self.given_tree.query_nearest(points, max_distance=self.tolerance, all_matches=False)
            for i, j in zip(*indices):
                nearest[i] = self.given_nodes[j]
        return nearest

    def _line_end_node(self, line, other, xy):
        for item in (line, other):
            for node, _ in item.ends:
                if self._offset(node, xy) <= _GRID:
                    return node
        return None

    def _separated(self, line, kind, j, point, other):
        level = other.level if other else self._edge_level(j)
        reason, severity = None, "info"
        if level != line.level:
            reason = "passes over" if line.level > level else "passes under"
        elif line.major != (other.major if other else self.majors[j]):
            reason, severity = "crosses a major road", "warning"
        if reason is None:
            return False
        label, other_kind = self._other(kind, j)
        self.resolver.issue("add", line.label, reason, point, severity, other=label, other_kind=other_kind)
        return True

    def _line_warnings(self, final, barriers):
        if barriers is not None:
            obstacles = geometries_in_crs(barriers, self.resolver.crs, "barriers").to_numpy()
            lines, objects = shapely.STRtree(obstacles).query(final, predicate="intersects")
            checked = set()
            for i, j in zip(lines, objects):
                if i not in checked and self.lines[i].level == 0:
                    point = shapely.point_on_surface(shapely.intersection(final[i], obstacles[j]))
                    self.resolver.issue("add", self.lines[i].label, "crosses a barrier", point, "warning")
                    checked.add(i)
        for i in np.flatnonzero(~shapely.is_simple(final)):
            self.resolver.issue("add", self.lines[i].label, "crosses itself", self.lines[i].original, "warning")
        self._along_edges(final)

    def _along_edges(self, final):
        lines, edges = self.resolver.query(final, predicate="dwithin", distance=self.tolerance)
        self._load_tags(edges)
        same = np.fromiter((self.lines[i].level == self._edge_level(j) for i, j in zip(lines, edges)), bool, len(lines))
        lines, edges = lines[same], edges[same]
        edge_geometries = self.resolver.geometry[edges]
        straight = (shapely.get_num_points(edge_geometries) == 2) & (shapely.get_num_points(final[lines]) == 2)
        straight_edges = edge_geometries[straight]
        straight_lines = final[lines[straight]]
        directions = _directions(straight_edges)
        anchor_directions = _directions(straight_lines)
        parallel = np.abs(np.sum(directions * anchor_directions, axis=1))
        sufficient = 0.5 * np.hypot(*directions.T) * np.hypot(*anchor_directions.T)
        keep = np.ones(len(edges), dtype=bool)
        keep[straight] = parallel >= sufficient
        lines, edges = lines[keep], edges[keep]
        used, indices = np.unique(lines, return_inverse=True)
        zones = shapely.buffer(final[used], self.tolerance, quad_segs=16)
        overlaps = shapely.intersection(edge_geometries[keep], zones[indices])
        intervals = _along_intervals(final, self.resolver.geometry, lines, edges, overlaps, edge_distances=False)
        lengths = shapely.length(final)
        for i, rows in intervals.items():
            if not lengths[i]:
                continue
            coverage = _union_length([(a, b) for _, a, b in rows]) / lengths[i]
            if coverage >= 0.5:
                by_edge = defaultdict(list)
                for edge, a, b in rows:
                    by_edge[edge].append((a, b))
                edge = max(by_edge, key=lambda j, shares=by_edge: _union_length(shares[j]))
                self.resolver.issue(
                    "add",
                    self.lines[i].label,
                    "along an edge",
                    self.lines[i].original,
                    "warning",
                    coverage=coverage,
                    other=self.resolver.edges.index[edge],
                    other_kind="edge",
                )

    def _pieces(self, line):
        geometry = line.geometry
        length = geometry.length
        u, v = (end[0] for end in line.ends)
        interior = []
        if line.junctions:
            points, nodes = zip(*line.junctions)
            distances = shapely.line_locate_point(geometry, points)
            for distance, node in sorted(zip(distances, nodes), key=lambda item: item[0]):
                if distance <= _GRID:
                    u = node
                elif distance >= length - _GRID:
                    v = node
                else:
                    interior.append((distance, node))
        stops = [(0, u)]
        for distance, node in interior:
            if node != stops[-1][1] and distance - stops[-1][0] > _GRID:
                stops.append((distance, node))
        if len(stops) > 1 and stops[-1][1] == v:
            stops.pop()
        if len(stops) == 1 and u == v:
            self.resolver.issue("add", line.label, "both ends at one node", line.original)
            return []
        stops.append((length, v))
        distances, nodes = zip(*stops)
        coordinates = [self._xy(node) for node in nodes]
        geometries = _split_lines(geometry, distances, coordinates)
        return list(zip(nodes, nodes[1:], geometries))

    def _emit(self):
        resolver = self.resolver
        line_nodes = []
        connected = set(self.graph_points)
        connected.update(node for cuts in resolver.cuts.values() for _, node in cuts)
        parents = {}

        def root(node):
            while node in parents:
                parent = parents[node]
                if parent in parents:
                    parents[node] = parents[parent]
                node = parent
            return node

        for line in self.lines:
            pieces = self._pieces(line)
            if not pieces:
                line_nodes.append(set())
                continue
            attrs = dict(line.attrs)
            oneway = bool(attrs.pop("oneway", False))
            if resolver.direction_column is not None:
                attrs[resolver.direction_column] = oneway
            lengths = [piece.length for _, _, piece in pieces]
            total = sum(lengths)
            if total <= 0:
                line_nodes.append(set())
                continue
            length = attrs.get("length_meter", total)
            time = attrs["time_min"] if "time_min" in attrs else length / (line.speed * 1000 / 60)
            used = set()
            for (u, v, piece), size in zip(pieces, lengths):
                if size <= 0:
                    continue
                share = size / total
                values = {**attrs, "length_meter": round(length * share, 3), "time_min": round(time * share, 3)}
                resolver.added.append({**values, "u": u, "v": v, "geometry": piece})
                resolver.add_sources.append((line.label, line.original))
                if resolver.graph.is_directed and resolver.direction_column is None and not oneway:
                    resolver.added.append({**values, "u": v, "v": u, "geometry": piece.reverse()})
                    resolver.add_sources.append((line.label, line.original))
                left, right = root(u), root(v)
                if left != right:
                    parents[left] = right
                used.update((u, v))
            line_nodes.append(used)
        roots = {root(node) for node in connected}
        for line, used in zip(self.lines, line_nodes):
            if used and not any(root(node) in roots for node in used):
                resolver.issue("add", line.label, "not connected", line.original, "warning")
        self._isolated(set().union(*line_nodes))

    def _isolated(self, used):
        for node, (label, point) in self.floating.items():
            if node not in used and not any(node in nodes for nodes in self.graph_cuts.values()):
                self.resolver.issue("node", label, "node is not connected", point, "warning")


def _split_lines(line, distances, coordinates):
    """Slice a line at ordered distances, optionally moving the cut coordinates."""
    vertices = np.asarray(line.coords)
    if vertices.shape[1] > 2:
        located = shapely.line_interpolate_point(line, distances)
        z = shapely.get_z(located)
        coordinates = [None if coord is None else (*coord, height) for coord, height in zip(coordinates, z)]
    if len(vertices) == 2:
        if any(coord is None for coord in coordinates):
            fractions = np.asarray(distances) / distances[-1]
            interpolated = vertices[0] + fractions[:, None] * (vertices[-1] - vertices[0])
            coordinates = [fallback if coord is None else coord for coord, fallback in zip(coordinates, interpolated)]
        return shapely.linestrings(np.stack((coordinates[:-1], coordinates[1:]), axis=1))
    steps = np.diff(vertices[:, :2], axis=0)
    cumulative = np.r_[0, np.cumsum(np.hypot(steps[:, 0], steps[:, 1]))]
    if any(coord is None for coord in coordinates):
        indices = np.clip(np.searchsorted(cumulative, distances, side="right") - 1, 0, len(vertices) - 2)
        lengths = cumulative[indices + 1] - cumulative[indices]
        fractions = np.divide(
            np.asarray(distances) - cumulative[indices], lengths, out=np.zeros(len(distances)), where=lengths > 0
        )
        interpolated = vertices[indices] + fractions[:, None] * (vertices[indices + 1] - vertices[indices])
        interpolated[0], interpolated[-1] = vertices[0], vertices[-1]
        coordinates = [fallback if coord is None else coord for coord, fallback in zip(coordinates, interpolated)]
    left = np.searchsorted(cumulative, distances[:-1], side="right")
    right = np.searchsorted(cumulative, distances[1:], side="left")
    return [LineString([a, *vertices[i:j], b]) for a, b, i, j in zip(coordinates, coordinates[1:], left, right)]


def _directions(lines):
    return shapely.get_coordinates(shapely.get_point(lines, -1)) - shapely.get_coordinates(shapely.get_point(lines, 0))


def _union_length(intervals):
    total, end = 0.0, -np.inf
    for start, stop in sorted(intervals):
        total += max(0.0, stop - max(start, end))
        end = max(end, stop)
    return total
