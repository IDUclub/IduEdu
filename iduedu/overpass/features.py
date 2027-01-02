"""Arbitrary OSM features (POIs, buildings, land use, ...) from Overpass or a local ``.pbf`` file.

:func:`get_osm_features` selects nodes, ways and relations by their tags inside a territory and returns them as
a GeoDataFrame, the same way in both data sources (see ``config.set_osm_source``).
"""

from __future__ import annotations

from typing import Mapping

import geopandas as gpd
import pandas as pd
from shapely import (
    GeometryCollection,
    LineString,
    MultiLineString,
    MultiPolygon,
    Point,
    Polygon,
    make_valid,
    unary_union,
)
from shapely.errors import GEOSException
from shapely.ops import polygonize_full

from iduedu import config
from iduedu.osm_pbf.filters import parse_way_filter
from iduedu.overpass import downloaders
from iduedu.overpass.cache import cache_load, cache_save_async
from iduedu.overpass.downloaders import _poly_to_overpass, _territory_4326

logger = config.logger

Clause = tuple[str, str, str | None, bool]

#: Keys whose closed ways are areas (unless tagged ``area=no``).
AREA_KEYS = frozenset(
    {
        "aeroway",
        "amenity",
        "boundary",
        "building",
        "building:part",
        "craft",
        "historic",
        "landuse",
        "leisure",
        "man_made",
        "military",
        "natural",
        "office",
        "place",
        "shop",
        "tourism",
    }
)
#: Values of ``natural`` drawn as closed lines rather than areas.
_LINEAR_NATURAL = frozenset({"coastline", "cliff", "ridge", "arete", "tree_row"})
_AREA_RELATIONS = frozenset({"multipolygon", "boundary"})


def tags_to_any_of(
    tags: Mapping[str, bool | str | list[str]] | None = None, filters: str | list[str] | None = None
) -> list[list[Clause]]:
    """Turn tag requests into groups of clauses: a feature matches when it matches every clause of any group.

    ``tags`` follows the OSMnx convention: ``{"building": True}`` selects every feature with the key,
    ``{"amenity": "school"}`` one value (numbers are compared as text, ``{"levels": 5}``) and
    ``{"amenity": ["school", "kindergarten"]}`` any of several values; the keys are alternatives. ``filters`` are Overpass tag filters such as ``'["shop"]["name"~"^A"]'``, each one a
    group of its own.
    """
    groups: list[list[Clause]] = []
    for key, value in (tags or {}).items():
        if value is True:
            groups.append([(key, "exists", None, False)])
        elif value is False or value is None:
            continue
        elif isinstance(value, (str, int, float)):
            groups.append([(key, "=", str(value), False)])
        else:
            groups.extend([(key, "=", str(one), False)] for one in value)
    for text in [filters] if isinstance(filters, str) else list(filters or []):
        clauses = parse_way_filter(text).clauses
        groups.append([(c.key, c.op, c.value, c.ignore_case) for c in clauses])
    return [group for group in groups if group]


def _quote(text: str) -> str:
    return '"' + text.replace("\\", "\\\\").replace('"', '\\"') + '"'


def _clause_to_overpass(clause: Clause) -> str:
    key, op, value, ignore_case = clause
    if op == "exists":
        return f"[{_quote(key)}]"
    if op == "absent":
        return f"[!{_quote(key)}]"
    suffix = ",i" if ignore_case and op in ("~", "!~") else ""
    return f"[{_quote(key)}{op}{_quote(value or '')}{suffix}]"


def overpass_features_query(polygon: Polygon | MultiPolygon, any_of: list[list[Clause]]) -> str:
    """Overpass QL query for the nodes, ways and relations matching ``any_of`` inside ``polygon``.

    A MultiPolygon gets one statement per part and group, so the gaps between the parts are not searched.
    """
    parts = list(polygon.geoms) if isinstance(polygon, MultiPolygon) else [polygon]
    statements = "".join(
        "nwr" + "".join(_clause_to_overpass(c) for c in group) + f'(poly:"{_poly_to_overpass(part)}");'
        for group in any_of
        for part in parts
    )
    return f"{config.overpass_header}\n({statements});\nout geom;"


def _line(points) -> LineString | None:
    coords = [(p["lon"], p["lat"]) for p in points or [] if p]
    return LineString(coords) if len(coords) >= 2 else None


def _is_area(tags: Mapping[str, str]) -> bool:
    area = tags.get("area")
    if area == "no":
        return False
    if area == "yes":
        return True
    if tags.get("natural") in _LINEAR_NATURAL:
        return False
    return any(key in tags for key in AREA_KEYS)


def _polygonal_part(geometry) -> Polygon | MultiPolygon | None:
    if geometry.is_empty:
        return None
    if isinstance(geometry, (Polygon, MultiPolygon)):
        return geometry
    if isinstance(geometry, GeometryCollection):
        parts = [part for item in geometry.geoms if (part := _polygonal_part(item)) is not None]
        if parts:
            return parts[0] if len(parts) == 1 else unary_union(parts)
    return None


def _repair_area(geometry) -> Polygon | MultiPolygon | None:
    return _polygonal_part(geometry if geometry.is_valid else make_valid(geometry))


def _union_rings(lines: list[LineString]):
    # Ordinary polygonize discards invalid rings, even when they enclose recoverable areas.
    polygons, _, _, invalid_rings = polygonize_full(lines)
    pieces = [*polygons.geoms, *(Polygon(ring.coords) for ring in invalid_rings.geoms)]
    return unary_union([area for piece in pieces if (area := _repair_area(piece)) is not None])


def _way_geometry(element: dict, tags: Mapping[str, str]):
    line = _line(element.get("geometry"))
    if line is None:
        return None
    if line.is_closed and len(line.coords) >= 4 and _is_area(tags):
        return _repair_area(Polygon(line.coords))
    return line


def _relation_geometry(element: dict, tags: Mapping[str, str]):
    members = element.get("members") or []
    if tags.get("type") in _AREA_RELATIONS:
        outers, inners = [], []
        for member in members:
            line = _line(member.get("geometry")) if member.get("type") == "way" else None
            if line is not None:
                (inners if member.get("role") == "inner" else outers).append(line)
        outer = _union_rings(outers)
        if outer.is_empty:
            return None
        if inners:
            outer = outer.difference(_union_rings(inners))
        return _repair_area(outer)
    lines = [line for m in members if m.get("type") == "way" and (line := _line(m.get("geometry"))) is not None]
    return MultiLineString(lines) if lines else None


def elements_to_gdf(elements: list[dict]) -> gpd.GeoDataFrame:
    """OSM elements in the Overpass ``out geom`` JSON form to a GeoDataFrame in EPSG:4326.

    Nodes become points; closed ways with area tags (``building``, ``landuse``, ``amenity``, ... or ``area=yes``)
    become polygons, other ways lines; multipolygon and boundary relations become (multi)polygons of their outer
    rings less the inner ones, other relations multilines of their ways. Elements without a geometry are left out.
    Invalid areas are repaired where possible, and elements that fail with a geometry error are left out with a warning.
    The columns are ``osm_type``, ``osm_id``, one column per tag key and ``geometry``.
    """
    rows, geometries, seen = [], [], set()
    skipped = 0
    for element in elements:
        kind, osm_id = element.get("type"), element.get("id")
        if (kind, osm_id) in seen:
            continue
        tags = element.get("tags") or {}
        try:
            if kind == "node" and "lat" in element and "lon" in element:
                geometry = Point(element["lon"], element["lat"])
            elif kind == "way":
                geometry = _way_geometry(element, tags)
            elif kind == "relation":
                geometry = _relation_geometry(element, tags)
            else:
                continue
        except GEOSException:
            skipped += 1
            continue
        if geometry is None:
            continue
        seen.add((kind, osm_id))
        rows.append({"osm_type": kind, "osm_id": osm_id, **tags})
        geometries.append(geometry)
    if skipped:
        logger.warning("Skipped {} OSM elements due to geometry errors.", skipped)
    frame = pd.DataFrame(rows) if rows else pd.DataFrame(columns=["osm_type", "osm_id"])
    return gpd.GeoDataFrame(frame, geometry=geometries, crs=4326)


def _overpass_elements(polygon: Polygon | MultiPolygon, any_of: list[list[Clause]]) -> list[dict]:
    query = overpass_features_query(polygon, any_of)
    cache_key_src = f"{config.overpass_url}\nPOST\n{query}"
    json_root = cache_load("features", cache_key_src)
    if json_root is None:
        logger.debug("Downloading OSM features ...")
        resp = downloaders._overpass_request(  # pylint: disable=protected-access
            method="POST", overpass_url=config.overpass_url, data={"data": query}
        )
        json_root = resp.json()
        cache_save_async("features", cache_key_src, json_root)
    else:
        logger.info("Cache hit. Retrieving OSM features from local cache.")
    return json_root.get("elements", [])


def get_osm_features(
    *,
    osm_id: int | None = None,
    territory: Polygon | MultiPolygon | gpd.GeoDataFrame | gpd.GeoSeries | None = None,
    tags: Mapping[str, bool | str | list[str]] | None = None,
    filters: str | list[str] | None = None,
) -> gpd.GeoDataFrame:
    """Download OSM features (points of interest, buildings, land use, ...) of a territory by their tags.

    The function returns the full geometries of nodes, ways, and relations that match the tags and intersect the
    territory.
    Invalid areas are repaired where possible, and elements that fail with a geometry error are left out with a warning.
    For a multipart territory, each part is searched separately. In PBF mode (``config.set_osm_source("pbf", ...)``),
    the data come from the local file instead of Overpass. The results match when the file contains the features,
    so use a regional extract (:func:`download_geofabrik_region`). Files cut by
    :func:`download_osm_pbf` or :func:`split_by_polygons` keep only street ways and transport routes; reading
    features from them logs a warning.

    Parameters:
        osm_id (int | None): OSM relation id of the territory.
        territory (Polygon | MultiPolygon | gpd.GeoDataFrame | gpd.GeoSeries | None): The territory itself in
            EPSG:4326, or a GeoDataFrame/GeoSeries in any CRS.
        tags (Mapping | None): Wanted tags: ``True`` for any value of a key, a string or number for one value, a
            list for any of several; the keys are alternatives.
        filters (str | list[str] | None): Overpass tag filters such as ``'["shop"]["name"~"^A"]'``; a feature
            matching any of them is returned too.

    Returns:
        (gpd.GeoDataFrame): One row per feature in EPSG:4326, with the columns ``osm_type``, ``osm_id``, one
        per tag key and ``geometry``.

    Examples:
        >>> import iduedu
        >>> schools = iduedu.get_osm_features(  # doctest: +SKIP
        ...     osm_id=1114252, tags={"amenity": ["school", "kindergarten"]}
        ... )
        >>> shops = iduedu.get_osm_features(osm_id=1114252, filters='["shop"]["name"]')  # doctest: +SKIP
        >>> cycleways = iduedu.get_osm_features(osm_id=1114252, tags={"highway": "cycleway"})
        >>> cycleways.geom_type.value_counts()
        LineString    10
        Name: count, dtype: int64
    """
    any_of = tags_to_any_of(tags, filters)
    if not any_of:
        raise ValueError("Specify the wanted features with tags or filters")
    polygon = _territory_4326(osm_id=osm_id, territory=territory)
    if downloaders.using_pbf():
        logger.debug(f"Reading OSM features from {downloaders.osm_source_label()} ...")
        elements = downloaders._pbf_source().features(polygon, any_of)  # pylint: disable=protected-access
    else:
        elements = _overpass_elements(polygon, any_of)
    features = elements_to_gdf(elements)
    logger.info(f"Got {len(features)} OSM features")
    return features
