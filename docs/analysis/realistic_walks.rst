.. meta::
   :title: Realistic pedestrian routes: turns, courtyards and several ways
   :description: Make walking routes and pedestrian flows closer to how people walk: a price for turns, courtyards found from buildings, factors of street classes, trips from homes to shops and stops, several near-shortest routes.

Realistic walks
===============

.. currentmodule:: iduedu

Overview
--------

The shortest path is a rough model of a walk. It turns at every corner to save a metre, cuts through courtyards, and
takes everybody along one line between two places. Four options bring routes and flows closer to how people walk. They
are off by default and can be combined:

.. list-table::
   :header-rows: 1
   :widths: 34 66

   * - What people do
     - How to include it
   * - Walk to shops and stops
     - :func:`assign_flows` with residents as sources and destinations as ``node_weights``
   * - Avoid turns
     - ``turn_cost`` of :func:`shortest_path`, :func:`alternative_paths`, :func:`od_matrix`, :func:`edge_betweenness`
       and :func:`assign_flows`
   * - Avoid courtyards, steps or driveways
     - :func:`find_courtyards` and :func:`add_felt_cost`, then ``weight="felt_cost"``
   * - Take different routes between the same places
     - ``route_spread`` of :func:`edge_betweenness` and :func:`assign_flows`

.. code-block:: python

   courtyards = iduedu.find_courtyards(walk, buildings, streets=drive)
   felt = iduedu.add_felt_cost(walk, {"steps": 2}, courtyards=courtyards)

   flows = iduedu.assign_flows(
       felt,
       source_nodes=residents.index,    # graph nodes of the homes
       source_flows=residents,          # people living there
       node_weights=shops_and_stops,    # attraction of every node
       decay="exp", beta=1 / 400, cutoff=1500,
       weight="felt_cost",
       turn_cost=10,                    # a turn is as unwelcome as 10 more metres
       route_spread=3,
   )

.. image:: ../home/flows.webp
   :alt: Streets of Vasilyevsky Island coloured by the number of walks from homes to shops and stops

Inputs
------

- ``turn_cost``: price of one turn in the units of ``weight`` (metres or minutes). ``turn_angle`` is the smallest
  change of direction that counts, 45° by default.
- ``route_spread``: how much the felt cost of a street varies between people. The felt cost of a walk of cost ``c`` has
  the mean ``c`` and the standard deviation ``sqrt(route_spread * c)``, which is 100 m for a walk of 1 km with
  ``route_spread=10``. The flows are averaged over ``route_samples`` runs, 20 by default.
- ``buildings``: footprints, for example ``get_osm_features(territory=area, tags={"building": True})``.
- ``streets``: the drive graph of the same place. Pavements in OpenStreetMap are often drawn apart from the street, and
  then the walk graph alone does not show where the streets run.

Method
------

**Turns.** An ordinary search over nodes cannot add a price for a turn, because it does not store the direction from
which a node was reached. IduEdu searches a larger graph whose states are the directed edges; a step between two edges
costs the second edge plus ``turn_cost`` when the direction changes by at least ``turn_angle``. Bends inside an edge
count too, after deviations of up to 5 m are smoothed out, so merging or splitting edges does not make turns free.
Boardings and rides have no turns.

Where pavements and crossings are drawn as separate lines, a path across a street bends twice, although people do not
feel this as two turns. Bends within 15 m therefore count as one manoeuvre: the direction after the short edges is
compared with the direction before them. Crossing a street straight on or changing its side costs nothing, and turning
off after the crossing costs one turn.

**Courtyards.** A point is in a courtyard when a building stands within 40 m and no street is visible within 60 m, that
is, the straight line to the nearest street crosses a building or there is no such street. An edge is a courtyard when
more than half of the points along it are in one.

**Several routes.** Every run draws the felt cost of each street from a gamma distribution with the mean ``c`` and the
variance ``route_spread * c``, finds the shortest paths and adds up the trips. Near-equal routes share the trips and
long detours get almost none (the probit-type assignment of Sheffi, 1985). To list distinct routes between two points,
use :func:`alternative_paths`.

Outputs
-------

Costs returned with ``turn_cost`` or a felt cost include the added prices, and ``cutoff`` and the decay apply to these
costs. For the real length or time of a route, sum ``length_meter`` or ``time_min`` over :func:`path_to_edges`.

Where the values come from
--------------------------

In a model of 776 walks recorded in Toronto, a turn weighs as much as 32 to 33 more metres, and a street with pavements
on both sides feels a third shorter (Lue, 2017). The factor 1.5 for courtyards is an assumption of the same size. The
factors of street classes are assumptions too and can be replaced with your own.

We compared the options with pedestrian counts at 100 places in Melbourne, 115 in Sydney and 160 in Toulouse. The
table gives the rank correlation between the counts and the modelled walks up to 1500 m on the busiest path within
20 m of a counting place:

.. list-table::
   :header-rows: 1
   :widths: 46 18 18 18

   * - Routes
     - Melbourne
     - Sydney
     - Toulouse
   * - Between all nodes, shortest paths
     - 0.45
     - 0.75
     - 0.70
   * - Between buildings, shops and stops, shortest paths
     - 0.68
     - 0.78
     - 0.76
   * - The same with ``turn_cost=10``
     - 0.70
     - 0.80
     - 0.77
   * - The same with ``turn_cost=33``
     - 0.70
     - 0.79
     - 0.76
   * - The same with courtyards × 1.5
     - 0.65
     - 0.77
     - 0.76
   * - The same with ``route_spread=3``
     - 0.72
     - 0.77
     - 0.75
   * - The same with ``route_spread=10``
     - 0.66
     - 0.76
     - 0.71

- Real origins and destinations matter most. They raise the correlation by 0.11 on average over the three cities.
- A small price for turns raises it in each of the three cities, by 0.015 on average. This is close to the error of the
  comparison, and a price of 33 does no better.
- Courtyards × 1.5 did not raise it in any of the three cities. Only about a dozen counting places stand in a courtyard,
  so these counts cannot confirm or reject the factor.
- ``route_spread=10`` lowers it, and 3 leaves it about the same. The option shows the alternatives to the shortest route;
  it does not make the flows closer to the counts.

The length of a manoeuvre, 15 m, was chosen on the same counts; 25 m matched about equally well. Basel was added
afterwards with all values fixed. Its 25 counters confirm the main result, with a correlation of 0.37 between all nodes
and 0.70 between buildings, shops, and stops. ``turn_cost=10`` and ``route_spread=3`` changed nothing there,
``turn_cost=33`` gave 0.67, and courtyards × 1.5 gave 0.65. In Dublin the walks did not match the 25 counters with any
option (0.24 at best). The values should therefore be checked against local counts where these exist.

Functions
---------

.. autosummary::
    :toctree: ../api/generated
    :nosignatures:

    find_courtyards
    add_felt_cost
    assign_flows
    edge_betweenness

Limitations
-----------

- A crossing longer than 15 m drawn as one line counts as a street of its own, so crossing a wide avenue can still cost
  two turns.
- With ``turn_cost`` the searched graph is several times larger, and routes, matrices and flows take about five times
  longer.
- ``turn_cost`` and ``route_spread`` do not work with a timetable; :func:`od_matrix` with ``turn_cost`` gives distances
  only.
- Courtyards are found from geometry alone, so a closed yard, a dark passage, and a pleasant garden get the same factor.

References
----------

- Lue, G. (2017). *Estimating a Toronto pedestrian route choice model using smartphone GPS data*. University of
  Toronto. `Slides <https://uttri.utoronto.ca/files/2017/02/Gregory-Lue-Thesis-Presentation.pdf>`__.
- City of Melbourne. `Pedestrian Counting System
  <https://data.melbourne.vic.gov.au/explore/dataset/pedestrian-counting-system-monthly-counts-per-hour/>`__.
- City of Sydney. `Walking counts
  <https://www.cityofsydney.nsw.gov.au/public-health-safety-programs/walking-counts>`__.
- Toulouse Métropole. `Comptages piétons
  <https://data.toulouse-metropole.fr/explore/dataset/comptages-pietons/>`__.
- Canton of Basel-Stadt. `Traffic counts of bicycles and pedestrians
  <https://data.bs.ch/explore/dataset/100013/>`__.
- Dublin City Council. `Dublin city centre footfall counters
  <https://data.gov.ie/dataset/dublin-city-centre-footfall-counters>`__.
- Sheffi, Y. (1985). *Urban Transportation Networks: Equilibrium Analysis with Mathematical Programming Methods*.
  Prentice-Hall.

Example notebook
----------------

:doc:`../examples/pedestrian_flows`
