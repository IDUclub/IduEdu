.. meta::
   :title: Clip, join, simplify and edit a city network graph
   :description: Clip a network by a polygon, take subgraphs and connected components, join graphs, simplify edges, merge junctions, add or close streets for a scenario, find gaps in footpaths, and connect buildings and services to the nearest edges.

Graph operations
================

.. currentmodule:: iduedu

Overview
--------

The editing functions inspect, cut, join and transform :class:`UrbanGraph` objects, and attach objects such as buildings
or stops to them. They return new graphs and leave the source unchanged. The matching :class:`UrbanGraph` methods change
the source graph with ``inplace=True``.

.. list-table::
   :header-rows: 1
   :widths: 28 72

   * - Task
     - Functions
   * - Connectivity
     - :func:`connected_components`, :func:`strongly_connected_components`, :func:`keep_largest_connected_component`
   * - Cutting and joining
     - :func:`subgraph_by_nodes`, :func:`clip_urban_graph`, :func:`join_urban_graphs`, :func:`relabel_urban_graph`
   * - Topology
     - :func:`to_directed`, :func:`to_undirected`, :func:`simplify_multiedges`, :func:`simplify_graph`,
       :func:`consolidate_intersections`,
       :func:`unique_segments`
   * - Objects
     - :func:`nearest_nodes`, :func:`nearest_edges`, :func:`project_objects2urban_graph`,
       :func:`apply_urban_graph_changes`
   * - Scenario edits
     - :class:`GraphEdits`, :func:`resolve_graph_edits`, :class:`UrbanGraphChanges`
   * - Gaps in footpaths
     - :func:`find_network_gaps`, :func:`close_network_gaps`
   * - Storage and checks
     - :func:`read_urban_graph`, :func:`write_urban_graph`, :func:`validate_graph`

Connectivity
------------

A route exists only inside one connected component. :func:`connected_components` finds the components of an undirected
graph; on a directed graph, :func:`weakly_connected_components` ignores the direction and
:func:`strongly_connected_components` keeps it, so every node of a strong component reaches every other. The
``number_*`` functions count components, and the ``largest_*`` functions return the node ids of the largest component.
:func:`keep_largest_connected_component` returns the subgraph of the largest component, using strong connectivity for
directed graphs. The builders do the same with ``keep_largest_subgraph=True``. Components are computed in the Rust core.

Cutting and joining
-------------------

:func:`subgraph_by_nodes` keeps the given nodes and the edges between them. :func:`clip_urban_graph` keeps the part
of a graph inside a polygon; a bare shapely polygon is read in EPSG:4326, as ``territory`` in the graph builders,
and a GeoSeries or GeoDataFrame in its own CRS. :func:`join_urban_graphs` concatenates the tables of compatible
graphs, and :func:`relabel_urban_graph` renumbers the nodes ``0 .. n-1``.

With ``by="coordinates"``, :func:`relabel_urban_graph` packs the latitude and longitude of every node, in units of 1e-7
degree (the precision of OpenStreetMap), into one int64 id. A street node then keeps its id when the graph is built
again from newer data, and the graphs of two neighbouring territories share the ids of their common nodes. Two nodes
whose coordinates round to the same 1e-7 degree (about 1 cm) would get one id, and the function raises an error. Public
transport graphs have such nodes, for example the stops of several routes at one platform; with ``on_duplicate="hash"``
each of them gets a negative id hashed from the coordinate id, its attributes and its rank among equal nodes, which
stays the same when the graph is built again in the same way. :func:`coordinate_node_ids` computes the ids of any
points, for example new nodes of a service.

Topology
--------

:func:`to_directed` returns a directed graph whose direction comes from a boolean column, ``oneway`` by default;
edges without a value get ``default_direction_value`` (``False``: both directions). :func:`to_undirected` drops the
direction. :func:`simplify_multiedges` keeps one of the parallel edges between two nodes, the cheapest by
``weight`` with ``rule="min"`` (the default).

:func:`consolidate_intersections` merges the nodes OSM draws for one junction, for example where two dual
carriageways cross. Nodes closer than ``tolerance`` form clusters (single linkage), and a cluster is split into the
parts that edges inside it connect, so a bridge above a road stays apart. Each part becomes one node at the mean
position of its members, and the edges keep their geometry with moved end points. Parts wider than ``max_span`` (four
times the tolerance by default) stay unmerged. Use the function for network statistics and centralities. Merging
junction nodes changes routing by removing turns and one-way links inside the junction.

:func:`simplify_graph` merges chains of edges through nodes of degree two into single edges, in any graph. Two edges
are merged at a node when they are the only edges there, the values of ``keys`` (by default every column except the
costs and the geometry) are equal, and their directions agree: two-way edges always, one-way edges only head to
tail. An edge drawn against the chain is turned, so the merged geometry runs from ``u`` to ``v``; ``length_meter``
and the ``time_*`` columns are summed. ``keep_nodes`` keeps the nodes other tables refer to; the nodes a walk graph
joins public transport at (platforms, subway entrances and exits) always stay. The merging runs in the
Rust core, about one second for a million edges.

:func:`unique_segments` returns the straight pieces of the edge geometries with every physical segment once, also
where two edges of a two-way street or a there-and-back pair share their points. Its total length is the network
length on the ground, which :func:`graph_stats` uses.

Objects
-------

:func:`nearest_nodes` returns the nearest graph node of every object, and :func:`nearest_edges` the nearest edge
with the distance to it and the position along it. Objects are matched by their representative point, a point
inside the geometry. Routing and analysis functions take objects with a ``graph_node_id`` column as they are and
match the others to their nearest nodes themselves.

:func:`project_objects2urban_graph` inserts objects into the graph. The nearest edge of every object within
``max_dist`` is split at the projection point, and with ``add_link_edge=True`` (the default) a new node for the object
and a link edge at ``speed_m_per_min`` join it to that point. The function returns an :class:`UrbanGraphChanges` with
the nodes and edges to add and the edges to delete. It also returns the node of every object. A service can store the
changes in its own tables or apply them with :func:`apply_urban_graph_changes`. :meth:`UrbanGraph.project_objects`
projects the objects and applies the changes in one call.

Each piece gets a share of the original edge's ``length_meter`` and ``time_min`` proportional to its geometric length
in the CRS used for splitting. The pieces preserve the original totals up to floating-point error. A link edge uses
its geometric length rounded to three decimal places and that length divided by ``speed_m_per_min``, with the time
rounded to two decimal places.

Scenario edits
--------------

A planning scenario closes streets, changes speeds or adds new links. Ids of nodes and edges change when the graph is
built again from newer OSM data, and a simplified edge has no OSM way id, so a stored scenario keeps its edits as lines.
:class:`GraphEdits` holds the tables: ``add`` with the lines of new edges and their attributes, ``nodes`` with points
where the user wants a junction, ``remove`` with anchor lines of the network to remove and ``update`` with anchor lines
and the new values of the edges along them. :func:`resolve_graph_edits` binds the edits to the current graph and returns
an :class:`UrbanGraphChanges` and a report of edits it could not bind or bound with uncertainty.

An anchor selects the edges that run along it within ``tolerance``; a street that only crosses the anchor is not
selected. An edge covered in part is split at the ends of the anchor, so only the covered part changes, even when
the rebuilt graph has its junctions elsewhere. In a directed graph ``direction="along"`` limits an edit to the
direction the anchor is drawn in, and a two-way edge becomes two one-way edges. ``speed_kmh`` in ``update`` sets
``time_min`` from the edge length. Each end of an added line is attached to a node within ``tolerance``, or splits
the nearest edge or added line there, or becomes a new node. ``edge_types`` keeps the edits on one layer, for example
the walking edges of an intermodal graph, whose transit edges often run along the same streets.

The function skips and reports an anchor if the graph covers less than ``min_coverage`` of its length. It also
skips and reports an added line that would connect a node to itself.

Every line has a level: the value of ``layer`` where the column exists, otherwise 1 for a ``bridge``, -1 for a
``tunnel`` and 0 on the ground. Passages through buildings are on the ground. The level decides what happens where an
added line crosses the network or another added line:

.. list-table::
   :header-rows: 1
   :widths: 45 55

   * - Crossing
     - Result
   * - Same level
     - A junction: both lines are split at one node
   * - Different levels
     - No junction; the line passes over or under
   * - Same level, one of the two is a motorway or a trunk road (``separate_highways``)
     - No junction and a warning: a bridge or a tunnel is probably missing
   * - A point of ``nodes`` at the crossing
     - A junction in any case

The function uses an existing node for a crossing within a metre of that node. It joins a bridge or tunnel to
the ground network at its ends and does not connect a line ending below a bridge to that bridge.
``crossings="ignore"`` binds only the ends and ignores levels.

The report has one row per problem, with its location in ``geometry``, plus ``reason``, ``severity``, and ``options``
for resolving it. ``skipped`` indicates an edit that was not applied, ``warning`` an applied edit to check, and
``info`` an explanation of a decision. Warnings name lines that cross ``barriers`` (water, railways, buildings) on the
ground, end near a street without reaching it, could end in two places, run along an existing street, or are not
connected to the network. To correct a place, change the line, give it a level or add a point to ``nodes``, and
resolve the edits again.

An editor keeps the original graph and all edits made so far, and resolves them against that graph after every
change: the spatial index of the graph is then built once. On a city graph with 800 000 edges one line takes about
20 ms to bind, a thousand lines about 3 s, and applying the changes about 75 ms.

:class:`UrbanGraphChanges` also sets new values on edges by key with
``edges_to_update``; :func:`apply_urban_graph_changes` deletes edges first, then updates, then adds.

.. code-block:: python

   edits = GraphEdits(
       remove=closed_streets,                                   # lines in any CRS
       update=slow_zone.assign(speed_kmh=20),
       add=new_paths.assign(highway="footway"),
   )
   changes, report = resolve_graph_edits(walk, edits, tolerance=5, speed_kmh=5, barriers=water)
   report[report["severity"] == "warning"]                  # places to check, with geometry
   scenario = apply_urban_graph_changes(walk, changes)

.. code-block:: python

   graph, home_nodes = walk.project_objects(homes, 5 * 1000 / 60, max_dist=200)
   homes["graph_node_id"] = home_nodes               # used by od_matrix, aggregate_objects, ...

Gaps
----

Footpaths of OpenStreetMap often stop a few metres before the next street, and a route then makes a long detour or does
not exist. :func:`find_network_gaps` starts from every dead end and from every node cut off from the largest connected
part, and looks for the nearest edge within ``max_gap`` metres that is far away along the network: at least
``min_ratio`` times the gap and ``min_saving`` metres more. ``dead_ends_only=False`` starts from every node and also
finds long detours between streets that pass each other. If a line crosses a feature in ``barriers``, such as a
building, water, a fence, or a railway, the function skips that line and checks the next nearest edge. Edges tagged as a
bridge or a tunnel are not joined to.

The result is a table of straight lines to check on a map, shortest first. :func:`close_network_gaps` adds the lines
you keep to the graph as edges in both directions and splits the edges they end in.

.. code-block:: python

   walk = iduedu.load_example("walk")
   gaps = iduedu.find_network_gaps(walk, 10, barriers=buildings)     # buildings: a GeoDataFrame in any CRS
   gaps[["gap_meter", "network_meter"]].describe()
   joined = iduedu.close_network_gaps(walk, gaps)

Storage and checks
------------------

:func:`write_urban_graph` and :func:`read_urban_graph` store and read ``.urbangraph`` archives, and
:func:`validate_graph` checks the tables after your own edits (see :doc:`urban_graph`).

Functions
---------

.. autosummary::
    :toctree: ../api/generated
    :nosignatures:

    connected_components
    weakly_connected_components
    strongly_connected_components
    number_connected_components
    number_weakly_connected_components
    number_strongly_connected_components
    largest_connected_component
    largest_weakly_connected_component
    largest_strongly_connected_component
    largest_component
    keep_largest_connected_component
    subgraph_by_nodes
    clip_urban_graph
    join_urban_graphs
    relabel_urban_graph
    coordinate_node_ids
    to_directed
    to_undirected
    simplify_multiedges
    simplify_graph
    consolidate_intersections
    unique_segments
    nearest_nodes
    nearest_edges
    project_objects2urban_graph
    apply_urban_graph_changes
    UrbanGraphChanges
    GraphEdits
    resolve_graph_edits
    find_network_gaps
    close_network_gaps
    read_urban_graph
    write_urban_graph
    validate_graph

NetworkX is not installed with IduEdu. Install it separately (``pip install networkx``) to use the helpers below;
without it they raise ``ImportError`` when called.

.. autosummary::
    :toctree: ../api/generated
    :nosignatures:

    urban_graph2nx_graph
    nx_graph2urban_graph
    graph2gdf
    gdf2graph
    keep_largest_nx_component
    clip_nx_graph
    read_gml
    write_gml
    reproject_graph

Figures
-------

.. figure:: https://raw.githubusercontent.com/IDUclub/IduEdu/assets/graph_operations.png
   :alt: Junctions of the drive graph before and after consolidate_intersections, and buildings joined to streets
   :align: center
   :width: 100%

   Vasilyevsky Island. Left and middle: junctions of the drive graph before and after
   ``consolidate_intersections(drive, 15)``, which reduces the district from 900 to 678 nodes; carriageways more
   than 15 m apart stay separate. Right: buildings joined to the nearest walkable edge by
   :meth:`UrbanGraph.project_objects`; orange lines are the new link edges.

Limitations
-----------

- :func:`consolidate_intersections` works with distances only and can join nodes that are close but belong to
  different junctions; check the result on a map and set ``tolerance`` to the width of the junctions.
- :func:`project_objects2urban_graph` attaches every object to one edge; an object far from any edge (beyond
  ``max_dist``) stays unattached.
- :func:`resolve_graph_edits` finds edges by distance: two streets closer than ``tolerance`` and running side by
  side are both selected by an anchor along one of them. Set ``tolerance`` below the distance between parallel
  carriageways, or limit the edits with ``edge_types``.

- The levels of :func:`resolve_graph_edits` are as good as the tags of the graph. On Vasilyevsky Island ``bridge``,
  ``tunnel`` and ``layer`` explain 185 of the 197 places where streets cross without a junction. Graphs hold ``layer``
  only when it is named in ``osm_edge_tags``; it separates two bridges above each other.
- The links returned by :func:`find_network_gaps` need checking. Without ``barriers``, proposed links can cross walls. A
  large ``max_gap`` can link opposite sides of a street where a driveway ends at the kerb. Streets cut at the border of
  the territory are dead ends as well.

Example notebooks
-----------------

:doc:`../examples/new_footbridge`, :doc:`../examples/network_cleanup`, :doc:`../examples/graph_operations`,
:doc:`../examples/connectivity`, :doc:`../examples/objects_and_nearest_nodes`
