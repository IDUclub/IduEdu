.. meta::
   :title: Multimodal graph in Python: walking and public transport in one network
   :description: Join a walking network with public transport from OpenStreetMap or GTFS into one intermodal graph and compute door-to-door travel times with walking, waiting, riding and transfers.

Intermodal graphs
=================

.. currentmodule:: iduedu

Overview
--------

An intermodal graph represents trips that combine walking, waiting, riding, and transfers. It joins the walk
and public-transport graphs by attaching platforms to the nearest walkable street. The shortest-path search
can then choose where to board or alight.

.. list-table::
   :header-rows: 1
   :widths: 30 70

   * - Function
     - Result
   * - :func:`get_intermodal_graph`
     - Builds the walk graph and the OSM public-transport graph of a territory and joins them
   * - :func:`join_pt_walk_graph`
     - Joins graphs that already exist, for example a GTFS graph (:doc:`gtfs`) and a walk graph

.. code-block:: python

   intermodal = iduedu.get_intermodal_graph(osm_id=1114252, pt_kwargs={"transport_types": ["bus", "tram", "subway"]})

   walk = iduedu.get_walk_graph(osm_id=1114252)
   gtfs = iduedu.get_gtfs_public_transport_graph("feed.zip", crs=walk.crs)
   intermodal = iduedu.join_pt_walk_graph(gtfs, walk, max_dist=30)

Inputs
------

``osm_id`` or ``territory``, ``clip_by_territory``, ``osm_edge_tags``
   Passed on to both builders (see :doc:`sources` and :doc:`streets`).

``walk_kwargs`` and ``pt_kwargs``
   Further arguments of :func:`get_walk_graph` (``walk_speed``, ``simplify``) and of
   :func:`get_public_transport_graph` (``transport_types``, ``transport_registry``). They override the shared
   arguments.

``max_dist``
   The largest distance, in metres, from a platform to the walk graph: 30 m in :func:`get_intermodal_graph` and
   20 m in :func:`join_pt_walk_graph`. Platforms farther away stay unconnected and are reported in the log.

``add_link_edge``
   ``True`` (the default) adds a walking edge from the platform to the street; ``False`` places the platform on
   the street itself.

``keep_largest_subgraph``
   Keep the largest connected component of the joined graph. Public-transport nodes dropped with smaller
   components are logged by type, because they mean that a mode lost its connection to the streets.

Both graphs must use the same CRS. :func:`get_intermodal_graph` uses a common CRS when it builds both for the
same territory. When preparing graphs for :func:`join_pt_walk_graph`, pass the walk graph's CRS to the
public-transport builder.

Method
------

1. The two graphs are built; :func:`get_intermodal_graph` runs both builders in parallel.
2. The walk graph is made directed, with every walking edge in both directions, because public-transport edges
   have a direction.
3. Every platform-like node of the public-transport graph (``platform`` and the entrances and exits of stations and the
   subway) is projected onto the nearest walking edge within ``max_dist`` with :func:`project_objects2urban_graph`. The
   pieces share the original walking edge's length and time in proportion to their geometric lengths. With
   ``add_link_edge``, a link edge at walking speed joins the platform to the projection point.
4. Projected platforms take the ids of their walk nodes and keep their attributes; the other public-transport nodes keep
   their ids and get new ones only where the walk graph already uses the same id. Public-transport edges are renumbered
   to match, and the two edge tables are joined.
5. With ``keep_largest_subgraph`` the largest connected component is kept.

A ``boarding`` edge from a platform to a route carries that route's waiting time. A transfer therefore includes
a new wait and, where needed, a walk between platforms (:doc:`public_transport`).

Outputs
-------

Both functions return a directed :class:`UrbanGraph` of type ``intermodal``. Edges have ``oneway`` and a ``type`` of
``walk`` or a public-transport type. The graph stores every walking edge once per direction. Routing functions use
``time_min`` to compute travel times, as on other graphs. For Vasilyevsky Island the joined graph has 23 665 nodes and
32 329 edges, with all 251 platforms attached to the streets.

Functions
---------

.. autosummary::
    :toctree: ../api/generated
    :nosignatures:

    get_intermodal_graph
    join_pt_walk_graph

Figures
-------

.. figure:: https://raw.githubusercontent.com/IDUclub/IduEdu/assets/building_intermodal.png
   :alt: The intermodal graph around Vasileostrovskaya station, and the minutes public transport saves from one place
   :align: center
   :width: 100%

   Left: the joined graph around Vasileostrovskaya subway station. Platforms (orange) sit at the streets, short black
   edges lead to the route stops of the lines, and the dashed edges lead from the entrances down to the station.
   Right: from one place in the west of the island, the minutes a route with public transport saves against walking
   only, for every node of the walk graph; in the east it exceeds 30 minutes.

Limitations
-----------

- Average boarding waits do not specify the time of the next departure.
- A platform farther than ``max_dist`` from any walkable street stays unconnected and, with
  ``keep_largest_subgraph``, is dropped with its routes when nothing else connects them.
- Changes between routes at one platform are free apart from the wait; walks inside large interchanges follow the
  mapped stop areas and pathways only.

Example notebook
----------------

:doc:`../examples/get_any_graph`
