.. meta::
   :title: Get OSM points of interest and buildings as a GeoDataFrame
   :description: Download shops, schools, buildings, land use or any other tagged OpenStreetMap objects for a territory into a GeoDataFrame, from the Overpass API or a local .osm.pbf file, with get_osm_features.

OSM features
============

.. currentmodule:: iduedu

Overview
--------

:func:`get_osm_features` loads OpenStreetMap objects other than graphs, such as points of interest, buildings or
land use, by their tags. It reads Overpass or a local ``.osm.pbf`` file, like the graph builders
(:doc:`sources`), and returns the same table from both.

.. code-block:: python

   schools = iduedu.get_osm_features(osm_id=1114252, tags={"amenity": ["school", "kindergarten"]})
   buildings = iduedu.get_osm_features(territory=poly, tags={"building": True})
   shops = iduedu.get_osm_features(territory=poly, filters='["shop"]["name"~"^A",i]')

Inputs
------

- ``osm_id`` or ``territory``: the territory, as in the graph builders. A territory of several parts is searched
  part by part, not as its convex hull.
- ``tags``: the wanted tags in the OSMnx form: ``True`` for any value of a key, a string or number for one value, a
  list for any of several. The keys are alternatives: ``{"amenity": "school", "building": True}`` returns schools and
  buildings.
- ``filters``: Overpass tag filters such as ``'["shop"]["name"]'``; every clause of one filter must hold, and an
  object matching any filter is returned. The supported clauses are listed in :doc:`sources`.

Method
------

Every tag group and every part of the territory becomes one ``nwr[...](poly:"..."); out geom;`` statement of
one Overpass query, cached on disk like the other queries. In pbf mode the Rust core reads the tagged nodes, the
ways and the relations that match in one pass per element kind, with the geometry of the relation members, and
selects those that intersect the territory.

The elements become geometries in EPSG:4326:

.. list-table::
   :header-rows: 1
   :widths: 34 66

   * - Element
     - Geometry
   * - Node
     - Point
   * - Closed way with an area key
     - Polygon. The area keys are ``building``, ``landuse``, ``amenity``, ``leisure``, ``natural`` and others
       (``AREA_KEYS``); ``area=yes`` and ``area=no`` decide first, and closed ``natural`` lines such as
       ``coastline`` or ``cliff`` stay lines.
   * - Other way
     - LineString
   * - ``multipolygon`` or ``boundary`` relation
     - Polygon or MultiPolygon: the outer rings less the inner ones
   * - Other relation
     - MultiLineString of its ways

Outputs
-------

A GeoDataFrame in EPSG:4326 with one row per object: ``osm_type`` (``node``, ``way`` or ``relation``),
``osm_id``, one column per tag key found and ``geometry``. Objects that match several tag groups appear once.

On a regional extract of 650 MB, the schools, the land use or the named shops of a city district take 6 to 15 s.

Functions
---------

.. autosummary::
    :toctree: ../api/generated
    :nosignatures:

    get_osm_features

Limitations
-----------

- Objects that intersect the territory are returned whole, not clipped to it.
- In pbf mode the file must hold the objects: use a regional extract (:func:`download_geofabrik_region`). Files cut
  by :func:`download_osm_pbf` or :func:`split_by_polygons` keep only street ways and transport routes; reading
  features from them logs a warning.
- A multipolygon whose rings do not close gives no geometry and is left out.
