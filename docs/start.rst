.. meta::
   :title: Getting started with IduEdu
   :description: Install IduEdu, try a ready-made district graph, and build a network from OpenStreetMap. Compute routes, travel-time matrices and measures of network accessibility.

Getting started
===============

IduEdu builds and analyses city transport networks. Each network is an :class:`~iduedu.UrbanGraph`, which stores nodes
and edges as GeoDataFrames in a local metric CRS. The default edge costs are ``length_meter`` in metres and ``time_min``
in minutes. The graph algorithms run in a compiled Rust extension.

Installation
------------

.. code-block:: bash

   pip install iduedu

IduEdu supports Python 3.11–3.14 on Linux, macOS and Windows. Wheels include the compiled Rust extension.
Building from source requires stable Rust 1.82 or newer, available through `rustup <https://rustup.rs>`__.

- ``iduedu[io]`` reads and writes ``.urbangraph`` archives.
- ``iduedu[elevation]`` reads elevation rasters.
- ``iduedu[examples]`` installs the dependencies used by the example notebooks.

Install NetworkX separately if you use the conversion helpers. For changes since 2.x, see :doc:`upgrading`.

Quickstart
----------

Try a ready-made district
~~~~~~~~~~~~~~~~~~~~~~~~~

Load the walking and public transport graph of a district of Saint Petersburg and find a route.
The first call downloads a small OSM extract from the IduEdu repository, and later calls use the cached file.

.. code-block:: python

   import iduedu

   graph = iduedu.load_example("graph")
   nodes = graph.nodes_gdf.index
   minutes, route = graph.shortest_path(nodes[0], nodes[-1])
   edges = graph.path_to_edges(route)

Build a graph for your own territory
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Use a local OSM extract for larger areas. The example below downloads the relevant Geofabrik extract on
first use and clips it to the territory.

.. code-block:: python

   import iduedu

   # Vasilyevsky Island district, Saint Petersburg (OSM relation 1114252)
   with iduedu.use_pbf(osm_id=1114252, region="northwestern-fed-district"):
       boundary = iduedu.get_4326_boundary(osm_id=1114252)
       graph = iduedu.get_intermodal_graph(territory=boundary, clip_by_territory=True)

Without the ``with`` block the same calls query Overpass. For timetable data from a local GTFS feed, see
:doc:`building/gtfs`.

Calculate travel times and network measures
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

An origin–destination matrix can use node IDs or GeoDataFrames whose features are matched to their nearest
nodes. With node IDs, the following example returns travel times in minutes for three origins and three
destinations, with a 30-minute cut-off.

.. code-block:: python

   nodes = graph.nodes_gdf.index
   matrix = graph.od_matrix(origin_nodes=nodes[:3], destination_nodes=nodes[-3:], weight="time_min", cutoff=30)

Pass your own GeoDataFrames of buildings and schools to compute travel times and count the schools reachable
within 10 or 20 minutes. Centrality measures use the same graph.

.. code-block:: python

   matrix = graph.od_matrix(gdf_origins=buildings, gdf_destinations=schools, cutoff=30)
   schools_within = iduedu.aggregate_objects(graph, [10, 20], gdf_origins=buildings, gdf_objects=schools)
   reach = iduedu.centrality(graph, ["reach", "harmonic"], cutoffs=[10, 20], weight="time_min")

Configuration
-------------

The global ``config`` object controls the Overpass endpoint and cache, historical OSM dates, which OSM tags
are kept on edges, and logging. See :doc:`configuration`.

.. code-block:: python

   from iduedu import config

   config.set_overpass_cache(cache_dir=".iduedu_cache", enabled=True)
   config.configure_logging(level="INFO")

Which function for which task
-----------------------------

.. list-table::
   :header-rows: 1
   :widths: 24 46 30

   * - Topic
     - Result
     - Functions
   * - Ready example data
     - A district's intermodal or walking graph, boundary, buildings or OSM extract
     - :func:`~iduedu.load_example`
   * - :doc:`building/sources`
     - OSM data from the Overpass API or from a local ``.osm.pbf`` file, downloaded from Geofabrik and cut to
       the territory
     - :func:`~iduedu.use_pbf`, :func:`~iduedu.download_osm_pbf`, :func:`~iduedu.split_by_polygons`
   * - :doc:`building/features`
     - Points of interest, buildings, land use and other OSM objects by their tags, as a GeoDataFrame
     - :func:`~iduedu.get_osm_features`
   * - :doc:`building/streets`
     - Walk, drive and bike graphs with travel times, kept OSM tags, bridges and tunnels, cycling stress levels
     - :func:`~iduedu.get_walk_graph`, :func:`~iduedu.get_drive_graph`, :func:`~iduedu.get_bike_graph`
   * - :doc:`Walking and driving <building/streets>`
     - One graph with walking and driving layers, vehicle access and parking
     - :func:`~iduedu.get_walk_drive_graph`, :func:`~iduedu.join_walk_drive_graph`
   * - :doc:`Street graph with modes <building/streets>`
     - A single street graph with walking, driving and cycling flags, and a graph for each mode
     - :func:`~iduedu.get_street_graph`, :func:`~iduedu.mode_graph`
   * - :doc:`building/public_transport`
     - Bus, trolleybus, tram, subway, monorail and train routes from OSM, timed by a speed model per mode
     - :func:`~iduedu.get_public_transport_graph`, :class:`~iduedu.TransportRegistry`
   * - :doc:`building/gtfs`
     - Public transport from GTFS Schedule feeds, with waiting times from the timetable
     - :func:`~iduedu.get_gtfs_public_transport_graph`, :func:`~iduedu.merge_gtfs_feeds`
   * - :doc:`building/intermodal`
     - Walking and public transport in one graph, joined at platforms and station entrances
     - :func:`~iduedu.get_intermodal_graph`, :func:`~iduedu.join_pt_walk_graph`
   * - :doc:`graph/urban_graph`
     - The graph model: node and edge tables, types, validation, storage, NetworkX
     - :class:`~iduedu.UrbanGraph`, :func:`~iduedu.read_urban_graph`
   * - :doc:`graph/operations`
     - Clipping, subgraphs, joins, components, merged junctions, objects projected onto edges
     - :func:`~iduedu.clip_urban_graph`, :func:`~iduedu.project_objects2urban_graph`
   * - :doc:`Scenario edits <graph/operations>`
     - Add, remove or update network links to test a scenario
     - :class:`~iduedu.GraphEdits`, :func:`~iduedu.resolve_graph_edits`, :func:`~iduedu.apply_urban_graph_changes`
   * - :doc:`Footpath gaps <graph/operations>`
     - Find and connect footpaths that stop short of a nearby street
     - :func:`~iduedu.find_network_gaps`, :func:`~iduedu.close_network_gaps`
   * - :doc:`routing/shortest_paths`
     - Costs and routes from one or many sources, origin–destination matrices
     - :func:`~iduedu.od_matrix`, :func:`~iduedu.single_source_dijkstra`
   * - :doc:`routing/point_to_point`
     - One route by bidirectional search, A* or ALT; alternative routes; k shortest routes
     - :func:`~iduedu.shortest_path`, :func:`~iduedu.alternative_paths`, :func:`~iduedu.k_shortest_paths`
   * - :doc:`routing/timetable`
     - Leave at a time or arrive by a time along GTFS or generated trips; transfer limits; departure windows
     - :func:`~iduedu.generate_timetable`, :func:`~iduedu.od_matrix`
   * - :doc:`analysis/statistics`
     - Length, density, junctions and directness of a network, by area or zone
     - :func:`~iduedu.graph_stats`, :func:`~iduedu.local_stats`
   * - :doc:`analysis/objects`
     - Nearest objects, counts and sums of objects within a travel cost, diversity
     - :func:`~iduedu.aggregate_objects`, :func:`~iduedu.nearest_objects`
   * - :doc:`analysis/centrality`
     - Reach, closeness, gravity and betweenness of nodes and edges
     - :func:`~iduedu.centrality`, :func:`~iduedu.edge_betweenness`
   * - :doc:`analysis/flows`
     - Trips from sources spread over destinations and summed on the edges along shortest paths
     - :func:`~iduedu.assign_flows`
   * - :doc:`analysis/realistic_walks`
     - Walks that avoid turns and courtyards and spread over several routes
     - :func:`~iduedu.find_courtyards`, :func:`~iduedu.add_felt_cost`
   * - :doc:`analysis/trips`
     - Walks, cars and passengers by hour from a table of trips: busy streets, jams, full vehicles
     - :func:`~iduedu.assign_trips`, :func:`~iduedu.assign_traffic`
   * - :doc:`analysis/steiner`
     - Low-cost connections between groups of nodes with free travel inside each group
     - :func:`~iduedu.steiner_tree`, :func:`~iduedu.steiner_tree_csr`
   * - :doc:`analysis/elevation`
     - Heights of nodes, grades of edges, travel times that depend on the grade
     - :func:`~iduedu.add_elevation`, :func:`~iduedu.apply_grade_speed`

:doc:`examples/index` contains executable notebooks. Isochrones, service provision, visibility, noise and insolation
on these graphs are in `ObjectNat <https://iduclub.github.io/ObjectNat/>`__.
