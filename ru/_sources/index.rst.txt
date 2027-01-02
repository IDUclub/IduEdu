:layout: landing

.. meta::
   :title: IduEdu: Python library for street, transit and multimodal city networks
   :description: IduEdu builds walk, drive, bike, public transport and intermodal graphs of a city from OpenStreetMap and GTFS in Python, and computes shortest paths, travel-time matrices, timetable routes, accessibility and centrality in a compiled Rust core.

.. toctree::
    :hidden:
    :maxdepth: 1

    start

.. toctree::
    :hidden:
    :caption: Building graphs
    :maxdepth: 1

    building/sources
    building/features
    building/streets
    building/public_transport
    building/gtfs
    building/intermodal

.. toctree::
    :hidden:
    :caption: Graph model
    :maxdepth: 1

    graph/urban_graph
    graph/operations

.. toctree::
    :hidden:
    :caption: Routing
    :maxdepth: 1

    routing/shortest_paths
    routing/point_to_point
    routing/timetable

.. toctree::
    :hidden:
    :caption: Network analysis
    :maxdepth: 1

    analysis/statistics
    analysis/objects
    analysis/centrality
    analysis/flows
    analysis/realistic_walks
    analysis/trips
    analysis/steiner
    analysis/elevation

.. toctree::
    :hidden:
    :maxdepth: 1

    examples/index

.. toctree::
    :hidden:
    :caption: Reference
    :maxdepth: 1

    api
    configuration
    performance
    upgrading

.. rst-class:: home

Streets and transit of a city in one graph
==========================================

.. container:: home-intro

   IduEdu is a Python library for GeoPandas users. It builds city networks from OpenStreetMap and GTFS, finds routes on
   them, and measures what can be reached.

   .. rst-class:: home-links

   :doc:`Get started <start>` :doc:`Example notebooks <examples/index>`

.. The maps are drawn by docs/home_maps.py, the layout is in docs/_static/home.css.

.. tab-set::
   :class: home-questions

   .. tab-item:: How far can you get in 45 minutes?

      .. image:: home/travel.webp
         :alt: Streets coloured by the time to reach them from one point on foot and by public transport

      .. container:: home-card

         .. rst-class:: home-scale home-scale-travel

         From 0 to 45 minutes from the black point, on foot and by public transport

         .. code-block:: python

            graph = get_intermodal_graph(territory=city)
            start = nearest_nodes(graph, home).iloc[0]
            minutes = single_source_dijkstra(
                graph, start, output="distances",
            )

         :doc:`How travel times are computed <routing/shortest_paths>`

   .. tab-item:: What would a new footbridge change?

      .. image:: home/bridge.webp
         :alt: Streets within a 20-minute walk before and after a footbridge is added across the river

      .. container:: home-card

         .. rst-class:: home-scale home-scale-bridge

         Blue is within 20 minutes on foot from the black point, orange is added by the bridge

         .. code-block:: python

            changes, report = resolve_graph_edits(
                walk, GraphEdits(add=bridge), speed_kmh=5,
            )
            after = apply_urban_graph_changes(walk, changes)

         :doc:`How lines are joined to the network <graph/operations>`

   .. tab-item:: Where do buses, trams and the metro run?

      .. image:: home/routes.webp
         :alt: Routes of buses, trolleybuses, trams and the metro over the streets

      .. container:: home-card

         .. rst-class:: home-scale home-scale-routes

         Bus, trolleybus, tram and metro

         .. code-block:: python

            transit = get_public_transport_graph(
                territory=city,
            )
            transit.edges_gdf.explore("type")

         :doc:`How routes are read from OpenStreetMap <building/public_transport>`

   .. tab-item:: Which streets carry the most walks?

      .. image:: home/flows.webp
         :alt: Streets drawn wider and darker where more walks from homes to shops and stops pass

      .. container:: home-card

         .. rst-class:: home-scale home-scale-flows

         From few to many walks from homes to shops and stops, which avoid turns and courtyards

         .. code-block:: python

            walks = assign_flows(
                felt, source_nodes=homes, source_flows=people,
                node_weights=shops_and_stops, beta=1 / 400,
                decay="exp", cutoff=1500, weight="felt_cost",
                turn_cost=10, route_spread=3,
            )

         :doc:`How walks are made realistic <analysis/realistic_walks>`

   .. tab-item:: How many shops are ten minutes away?

      .. image:: home/shops.webp
         :alt: Streets coloured by the number of shops within ten minutes on foot

      .. container:: home-card

         .. rst-class:: home-scale home-scale-shops

         From 0 to 400 shops within 10 minutes on foot

         .. code-block:: python

            shops = get_osm_features(
                territory=city, tags={"shop": True},
            )
            nearby = aggregate_objects(
                walk, 10, gdf_origins=homes, gdf_objects=shops,
            )

         :doc:`How objects are counted <analysis/objects>`

   .. tab-item:: Where is it calm to cycle?

      .. image:: home/cycling.webp
         :alt: Streets coloured by the level of traffic stress for cyclists

      .. container:: home-card

         .. rst-class:: home-scale home-scale-cycling

         From calm streets to heavy traffic, four levels of stress

         .. code-block:: python

            bike = get_bike_graph(territory=city)
            calm = bike.edges_gdf.query("lts <= 2")

         :doc:`How traffic stress is rated <building/streets>`

.. container:: home-groups

   .. container:: home-group

      .. rubric:: Build
         :heading-level: 2

      Networks from OpenStreetMap and GTFS

      :doc:`Data sources <building/sources>`
         Overpass or a Geofabrik file cut to your area
      :doc:`OSM features <building/features>`
         Shops, schools, buildings and land use by tags
      :doc:`Street graphs <building/streets>`
         Walking, driving, cycling, and driving with parking
      :doc:`Public transport <building/public_transport>`
         Routes from OSM timed by a speed model per mode
      :doc:`GTFS <building/gtfs>`
         Feeds, waits from the timetable, several feeds merged
      :doc:`Intermodal graphs <building/intermodal>`
         Walking and public transport from door to door

   .. container:: home-group

      .. rubric:: Edit
         :heading-level: 2

      Graphs as tables you can change

      :doc:`UrbanGraph model <graph/urban_graph>`
         Nodes and edges as GeoDataFrames, checks and files
      :doc:`Graph operations <graph/operations>`
         New streets and bridges, clipping, joins, gaps in footpaths

   .. container:: home-group

      .. rubric:: Route
         :heading-level: 2

      Times and paths between places

      :doc:`Shortest paths <routing/shortest_paths>`
         Travel times and matrices for many origins
      :doc:`Point to point <routing/point_to_point>`
         One fast route, alternatives, k shortest routes
      :doc:`Timetable routing <routing/timetable>`
         Leave at a time or arrive by a time, limit transfers

   .. container:: home-group

      .. rubric:: Measure
         :heading-level: 2

      What the network gives to places

      :doc:`Statistics <analysis/statistics>`
         Length, density and directness by zone
      :doc:`Objects nearby <analysis/objects>`
         Nearest objects, counts and diversity
      :doc:`Centrality <analysis/centrality>`
         Reach, closeness and betweenness
      :doc:`Flows <analysis/flows>`
         Trips summed on the streets they use
      :doc:`Realistic walks <analysis/realistic_walks>`
         Fewer turns and courtyards, several routes
      :doc:`Trips by time of day <analysis/trips>`
         Traffic jams and full buses, hour by hour
      :doc:`Steiner trees <analysis/steiner>`
         Cheap links between groups of places
      :doc:`Elevation <analysis/elevation>`
         Heights, grades and slower uphill walks

.. container:: home-start

   .. container:: home-try

      .. rubric:: Try it on a ready district
         :heading-level: 2

      The example data covers Vasilyevsky Island in Saint Petersburg. The file takes less than 1 MB, and the graph is
      built on your computer in a few seconds.

      .. code-block:: console

         pip install "iduedu[examples]"

   .. code-block:: python

      import iduedu

      graph = iduedu.load_example("graph")  # walking and public transport
      nodes = graph.nodes_gdf.index

      minutes, route = graph.shortest_path(nodes[0], nodes[-1])
      graph.path_to_edges(route).plot()

.. container:: home-numbers

   .. rubric:: Fast enough for a whole city
      :heading-level: 2

   Street graphs are built 5–16 times faster than with OSMnx, and travel-time matrices are computed 3–25 times faster
   than with NetworKit. :doc:`How it was measured <performance>`

.. container:: home-about

   .. container:: home-column

      .. rubric:: Contacts
         :heading-level: 2

      Issues and pull requests are welcome on `GitHub <https://github.com/IDUclub/IduEdu>`__; the workflow is described
      in ``CONTRIBUTING.md``. `ObjectNat <https://iduclub.github.io/ObjectNat/>`__ computes isochrones, service
      provision, visibility, noise, and sunlight on these graphs.

      - `NCCR <https://actcognitive.org/>`_, National Center for Cognitive Research
      - `IDU <https://idu.itmo.ru/>`_, Institute of Design and Urban Studies
      - `Natalya Chichkova <https://t.me/nancy_nat>`_, project manager
      - `Danila Oleynikov (Donny) <https://t.me/ddonny_dd>`_, lead software engineer

   .. container:: home-column

      .. rubric:: License and citation
         :heading-level: 2

      IduEdu is distributed under the BSD 3-Clause license (``LICENSE.txt``). To cite it, use the metadata in
      `CITATION.cff <https://github.com/IDUclub/IduEdu/blob/main/CITATION.cff>`__ (on GitHub, **Cite this repository**
      exports it as APA or BibTeX). Publications describing IduEdu will be listed here.

      This research is financially supported by the Foundation for National Technology Initiative's Projects Support
      as a part of the roadmap implementation for the development of the high-tech field of Artificial Intelligence
      for the period up to 2030 (agreement 70-2021-00187).

      Map data: © OpenStreetMap contributors.
