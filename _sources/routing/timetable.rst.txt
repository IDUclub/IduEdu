.. meta::
   :title: Public transport routing by timetable: departure and arrival time
   :description: Route on GTFS or generated timetables: leave at a time or arrive by a time, limit transfers, and compute the median or mean travel time over a window of departures, for single routes and whole matrices.

Routing by timetable
====================

.. currentmodule:: iduedu

Overview
--------

A public-transport graph stores average waits: a boarding edge costs half the interval between departures, and
a ride costs the average run time. Such a graph answers "how long does the trip take on average", but not "how
long does it take if I leave at 08:05" or "when must I leave to arrive by 09:00". A graph with a timetable
answers both. The graph itself does not change: :class:`UrbanGraph` carries an optional table of trips,
``timetable``, next to the edges, and the routing and analysis functions follow it when they are given a time.

.. list-table::
   :header-rows: 1
   :widths: 34 66

   * - Parameter
     - Meaning
   * - ``departure_time``
     - Leave the sources at this time of the service day; costs are minutes after it
   * - ``arrival_time``
     - Arrive at the sources (``reverse=True``) or at the destinations (:func:`od_matrix`) by this time; costs are
       minutes between the latest departure that still arrives in time and the arrival time
   * - ``max_transfers``
     - The most transfers between vehicles; costs are those of the best routes within the limit
   * - ``min_transfer_min``
     - Minutes a transfer needs at least: every boarding after the first catches only trips that leave this long
       after the passenger reaches the platform
   * - ``stat``
     - With a window of departure or arrival times, the statistic of the costs over the window

Without ``departure_time`` and ``arrival_time`` every function works on the static weights, exactly as before.

Inputs
------

A timetable comes from a GTFS feed or is generated for OpenStreetMap routes:

- :func:`get_gtfs_public_transport_graph` attaches the trips of one service day (``timetable=True``, the default,
  with ``service_date`` or a period that resolves to one day). Every trip of that day is kept, not only those of
  the ``start_time``–``end_time`` window that sets the static waits; ``frequencies.txt`` trips are expanded into
  one trip per departure. Times are minutes after midnight of the service day and may pass 24:00.
- :func:`generate_timetable` turns the OSM routes of a public-transport or intermodal graph into trips: one
  departure every headway of the route, the first one at a random moment within the first headway (``seed``),
  and the later stops shifted by the run times of the graph. The headway is ``headway_min`` if given, else the
  route's ``interval`` tag, else an estimate of the headway model, else twice the average wait of the mode in the
  registry; ``graph.routes`` records the value and its source. The result is meaningful as an average over a
  window of departures, not at one minute.

The headway model estimates a route's headway from its own OSM data: length, stops and their spacing, how many
other lines serve its stops, the density of stops around it, the tags of its number, and how many routes of the
same mode lie within 3 and 10 km. For buses it also uses the route number, its rank among the numbers of the bus
routes within 10 km, and the share of the route's stops tagged ``shelter=yes``. None of these depends on how far the
graph extends, so clipping a graph to a city leaves the estimates of its routes unchanged. It was fitted on OSM routes
whose GTFS feeds publish the headway of the same line. The bus model estimates the 0.4 quantile of the headway,
not its median, since frequent routes are otherwise given too long a headway; on 134 cities held out of the
fit its typical error was 1.72× (2.00× with the registry constant), and 1.48× (1.73×) on routes running at least
every 20 minutes. For the other modes the typical error on held-out cities was 1.33× for trams (1.44×), 1.39× for
trolleybuses (1.69×), 1.30× for the subway (1.64×) and 1.64× for trains (2.22×).

The table has one row per trip and stop: ``pattern_id``, ``trip_id``, ``stop_position``, ``arrival_min``,
``departure_min``. A pattern is one sequence of stops; its travel edges carry ``pattern_id`` and the position of
their first stop. The timetable follows the graph through copies, clipping, joins (:func:`join_pt_walk_graph`,
:func:`get_intermodal_graph`) and ``.urbangraph`` archives.

Times are given as ``"HH:MM"``, ``"HH:MM:SS"`` (hours may exceed 23), a :class:`datetime.time` or minutes after
midnight. A window is a tuple ``(start, end)`` or ``(start, end, step)``: the times ``start``, ``start + step``, …
below ``end``, every minute by default. Searches with a time need ``weight="time_min"`` and a directed graph.

Method
------

1. The trips are bound to the arcs of the adjacency matrix: every travel edge of a pattern gets the departures
   and arrivals of its trips, sorted by departure, with the earliest arrival of every later departure stored
   next to them, so a trip that overtakes another one is used.
2. One search per source runs the same Dijkstra as the static functions, with a clock: a node is reached at a
   time instead of a cost. Walking and other edges without trips cost their ``time_min``. A boarding edge waits
   for the next departure from its route stop and counts one boarding, so the route stop is reached when the trip
   leaves, as on the static graph, where boarding carries the average wait. A travel edge reached at time ``t``
   is taken by the first trip that leaves at ``t`` or later and costs the time until that trip arrives at the
   next stop; a passenger who stays on board rides on without boarding again.
3. With ``max_transfers``, a node keeps every arrival that needs fewer boardings than all earlier arrivals there,
   as the rounds of RAPTOR do (Delling et al., 2015): the earliest arrival with any number of boardings, then
   later ones with fewer. The cost of a node is its earliest arrival within the limit, and its route follows the
   arrivals it was reached through, which need not be the earliest ones of the nodes on the way. With
   ``min_transfer_min`` an arrival also remembers whether it has boarded, and every boarding after the first waits
   for a trip that leaves at least that many minutes later; an arrival that has not boarded yet is kept beside an
   equally early one that has.
4. ``arrival_time`` runs the same search backwards on the reversed graph with the clock mirrored: the latest
   trip that still arrives in time becomes the first one that leaves after it. :func:`od_matrix` with
   ``departure_time`` searches from every origin, because the costs of a timetable are not symmetric in time and
   the reversed shortcut of static tables does not hold.
5. A window runs the searches once per time and reduces the costs with ``stat``: ``"mean"`` (the default),
   ``"median"``, ``"min"``, ``"max"`` or a percentile. Unreachable pairs count as infinite. With a ``cutoff``,
   the mean and the percentiles are taken over searches without it and the cutoff applies to the statistic, so one
   slow departure does not make a target unreachable; ``"min"`` and ``"max"`` give the same result with the cutoff
   applied to each search, which is faster. Without ``max_transfers`` and ``min_transfer_min`` the searches of a
   window run from the latest time back to the earliest and keep the arrivals of the later ones: an arrival that is
   not earlier than the one reached by leaving later is not followed further, since waiting for the later departure
   is as good. The costs are those of separate searches, and a window with a short step takes several times less
   time.
6. A scenario edit of a travel edge is applied to the trips: each travel edge keeps ``timetable_base_min``, its
   ``time_min`` when the timetable was made, and the difference shifts that segment and every later stop of the
   pattern.

The compiled timetable is cached with the adjacency matrix and rebuilt when the edges or the timetable change.

Point-to-point routes (:doc:`point_to_point`) use the same clock. ``method="dijkstra"`` stops at the target, and
``"auto"``, the default, chooses it when a time is given. ``"astar"`` adds the straight-line estimate of the static
graph; waiting only adds time, so the estimate stays a lower bound. ``"alt"`` builds its landmark tables on the
static graph with boardings at no cost and every ride at its shortest run time, a lower bound of any trip on the
timetable. The bidirectional search needs costs that do not depend on time and raises an error with a time.
:func:`k_shortest_paths` starts every detour (spur) with the time and boardings reached along the shared part of
the route, and :func:`alternative_paths` delays the arrival along the edges of the routes found so far by the
penalty; the reported costs follow the timetable without penalties.

Betweenness (:func:`centrality`, :func:`edge_betweenness`) and :func:`assign_flows` run on the trees of these
searches, every source leaving at ``departure_time``. Without ``max_transfers`` and ``min_transfer_min``, a node
reached equally early through several nodes shares its paths between them, as equal costs do on the static graph:
walking to a stop and riding to it can tie. Among nodes reached in the same minute through edges that cost nothing
(alighting, a boarding whose trip leaves at once), boarding the trip one has just left does not count as another
route. With either option every node has one route, the one its earliest arrival was reached through. Flows always
follow the search tree.

Outputs
-------

The functions return the same tables as on the static graph (see :doc:`shortest_paths`), with costs in minutes
after the departure, or before the arrival. :func:`aggregate_objects`, :func:`diversity` and :func:`centrality`
count what is reachable within the cutoffs leaving (or arriving) at the time; :func:`nearest_objects` returns the
nearest objects for one time. The time is kept at the end it is given for: with ``direction="from"``,
``departure_time`` is the departure from the origins and ``arrival_time`` the arrival at the objects.

.. code-block:: python

   import iduedu as ie

   pt = ie.get_gtfs_public_transport_graph("feed.zip", service_date="2026-10-14")
   graph = ie.join_pt_walk_graph(pt, walk)

   # Leave at 08:05: minutes to every school.
   graph.od_matrix(gdf_origins=homes, gdf_destinations=schools, departure_time="08:05")
   # Average over the hour 08:00-09:00, at most one transfer.
   graph.od_matrix(
       gdf_origins=homes, gdf_destinations=schools, departure_time=("08:00", "09:00"), stat="mean", max_transfers=1
   )
   # Arrive at school by 08:30: minutes before 08:30 the trip must start.
   graph.od_matrix(gdf_origins=homes, gdf_destinations=schools, arrival_time="08:30")

   # OSM routes: generated trips, results averaged over a window.
   graph = ie.generate_timetable(ie.get_intermodal_graph(territory=area), seed=1)
   graph.aggregate_objects(30, gdf_origins=homes, gdf_objects=shops, departure_time=("08:00", "09:00"))

Functions
---------

.. autosummary::
    :toctree: ../api/generated
    :nosignatures:

    generate_timetable

The routing functions of :doc:`shortest_paths` and :doc:`point_to_point` and the analysis functions
:func:`nearest_objects`, :func:`aggregate_objects`, :func:`diversity`, :func:`centrality`, :func:`edge_betweenness`
and :func:`assign_flows` take ``departure_time``, ``max_transfers``, ``min_transfer_min`` and, where it applies,
``arrival_time`` and ``stat``.

Figures
-------

.. figure:: https://raw.githubusercontent.com/IDUclub/IduEdu/assets/timetable_travel_time.png
   :alt: Static and mean timetable travel times from Primorskaya, and their difference
   :align: center
   :width: 100%

   Travel times from Primorskaya (black dot) to walking nodes on Vasilyevsky Island. The first two panels show
   the static average-wait model and the mean over departures from 08:00 to 09:00 on the generated OSM timetable.
   The difference is timetable minus static: blue means a shorter trip on the timetable, orange a longer one.

Limitations
-----------

- One service day per graph: the day is chosen when the graph is built.
- Point-to-point routes take one time, not a window; betweenness, :func:`edge_betweenness` and
  :func:`assign_flows` take ``departure_time`` only.
- ``min_transfer_min`` is one value for every transfer; a longer walk between platforms is set on its edges.
- Generated OSM timetables are regular and their phases random; read their results as averages over a window.
- Model headways are typical values for a route like this one, not its schedule: a single route may be off by a
  factor of two or more, and rush hours and evenings are not told apart.
- With generated OSM timetables, travel times can differ from GTFS more than headways do because the OSM network
  can be faster or slower than the schedule (in Saint Petersburg, the OSM graph is faster than GTFS even with
  the registry constant).

References
----------

Delling, D., Pajor, T. and Werneck, R. F. (2015). Round-based public transit routing. *Transportation Science*,
49(3), 591–604.

Example notebook
----------------

:doc:`../examples/timetable_routing`
