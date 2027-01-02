.. meta::
   :title: Get OSM points of interest and buildings as a GeoDataFrame
   :description: Download shops, schools, buildings, land use or any other tagged OpenStreetMap objects for a territory into a GeoDataFrame, from the Overpass API or a local .osm.pbf file, with get_osm_features.

OSM features
============

.. currentmodule:: iduedu

Overview
--------

:func:`get_osm_features` selects OpenStreetMap objects such as points of interest, buildings, and land use by
their tags. Like the graph builders (:doc:`sources`), it reads from Overpass or a local ``.osm.pbf`` file. Both
sources produce the same table.

.. code-block:: python

   schools = iduedu.get_osm_features(osm_id=1114252, tags={"amenity": ["school", "kindergarten"]})
   buildings = iduedu.get_osm_features(territory=poly, tags={"building": True})
   shops = iduedu.get_osm_features(territory=poly, filters='["shop"]["name"~"^A",i]')

Inputs
------

- ``osm_id`` or ``territory``: the territory, as in the graph builders. The function searches the individual parts
  of a multipart territory and excludes any gaps within its convex hull.
- ``tags``: tags in OSMnx format. Use ``True`` for any value of a key, a string or number for one value, or a
  list for several accepted values. An object can match any of the keys, so
  ``{"amenity": "school", "building": True}`` returns schools and buildings.
- ``filters``: Overpass tag filters such as ``'["shop"]["name"]'``; every clause of one filter must hold, and an
  object matching any filter is returned. The supported clauses are listed in :doc:`sources`.

Method
------

Every tag group and every part of the territory becomes one ``nwr[...](poly:"..."); out geom;`` statement of one
Overpass query, cached on disk like the other queries. In PBF mode, the Rust core makes one pass per element type
(nodes, ways, and relations), reads matching elements and the geometry of relation members, and selects elements that
intersect the territory.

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

The function returns a GeoDataFrame in EPSG:4326 with one row per object. It contains ``osm_type`` (``node``,
``way``, or ``relation``), ``osm_id``, one column per tag key found, and ``geometry``. Objects that match several tag
groups appear once. On a 650 MB regional extract, a query for schools, land use, or named shops in a city district
takes 6 to 15 s.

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

Example notebook
----------------

:doc:`../examples/osm_features`
