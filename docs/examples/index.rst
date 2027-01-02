.. meta::
   :title: IduEdu example notebooks
   :description: Jupyter notebooks with IduEdu: building city graphs from OpenStreetMap and GTFS, travel-time matrices, timetable routing, accessibility, connectivity, elevation and network analysis.

Examples
========

Every notebook runs on Vasilyevsky Island in Saint Petersburg (OSM relation 1114252) and ends with the changes
needed for your own area. The notebooks are stored with their outputs. The button at the top of each one opens it in
Google Colab, where it runs without installation. :func:`~iduedu.load_example` reads the data from a small file in the
repository, so no Overpass request is needed; only :doc:`osm_features` asks Overpass. The reference page of every
function has a short example of its own.

.. list-table::
   :header-rows: 1
   :widths: 32 68

   * - Notebook
     - Contents
   * - :doc:`get_any_graph`
     - Drive, walk, public-transport and intermodal graphs; ``simplify`` and clipping
   * - :doc:`street_networks`
     - Cycling with the level of traffic stress, one network for all modes, trips by car with parking
   * - :doc:`osm_features`
     - Schools, parks, and shops by their tags, the walk to the nearest school
   * - :doc:`transit_routes`
     - The table of routes, the stops of one route, routes near a place, modes compared
   * - :doc:`urban_graph_basics`
     - The node and edge tables, validation, adjacency matrices, ``.urbangraph`` archives
   * - :doc:`graph_operations`
     - Subgraphs, clipping, joins, relabelling, direction and parallel edges
   * - :doc:`new_footbridge`
     - A bridge drawn as a line: which streets become closer, places the graph editor asks to check
   * - :doc:`network_cleanup`
     - Paths that stop short of a street, junctions of many nodes, simplification
   * - :doc:`connectivity`
     - Connected, weakly and strongly connected components
   * - :doc:`objects_and_nearest_nodes`
     - Nearest nodes and edges, objects projected onto the graph
   * - :doc:`shortest_paths`
     - Costs and routes from one or many sources, OD matrices, lazy paths, matrices in blocks
   * - :doc:`routing_methods`
     - Bidirectional search, A* and ALT compared; alternative routes and k shortest routes
   * - :doc:`timetable_routing`
     - Generate an OSM timetable; route by departure or arrival time, average over a window and limit transfers
   * - :doc:`network_analysis`
     - Network statistics by zone and around nodes, residents within a walking time, nearest objects, diversity,
       centralities
   * - :doc:`pedestrian_flows`
     - Walks from homes to stops, courtyards, turns, and several ways between the same places
   * - :doc:`trips_by_hour`
     - A table of trips on foot, by car with traffic jams, and by public transport with full vehicles
   * - :doc:`steiner_tree`
     - Streets of a small total length that connect given buildings
   * - :doc:`elevation`
     - Heights and grades, walking times on slopes, a bike graph with its level of traffic stress
   * - :doc:`transport_registry`
     - The default speeds and waits of public transport, a custom registry
   * - :doc:`gtfs_public_transport`
     - A graph from GTFS feeds: service days, waits, merging feeds, joining with a walk graph

.. toctree::
    :hidden:
    :maxdepth: 1

    get_any_graph
    street_networks
    osm_features
    transit_routes
    urban_graph_basics
    graph_operations
    new_footbridge
    network_cleanup
    connectivity
    objects_and_nearest_nodes
    shortest_paths
    routing_methods
    timetable_routing
    network_analysis
    pedestrian_flows
    trips_by_hour
    steiner_tree
    elevation
    transport_registry
    gtfs_public_transport
