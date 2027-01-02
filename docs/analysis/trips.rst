.. meta::
   :title: Simulate pedestrian, car and public transport flows by hour from an origin-destination table
   :description: Put an origin-destination table with departure times on a city network: people on streets, congested car traffic at user equilibrium and passengers in every bus, tram and train by hour, with full vehicles.

Trips by time of day
====================

.. currentmodule:: iduedu

Overview
--------

When it is known who goes where and when, these functions put the trips on the network and sum them by the hour:

.. list-table::
   :header-rows: 1
   :widths: 22 30 48

   * - Trips
     - Function
     - Result for every hour
   * - On foot
     - :func:`assign_trips` on a walk graph
     - People on every street
   * - By car
     - :func:`assign_traffic` on a drive graph
     - Vehicles, travel times and the share of the capacity taken on every road, with traffic jams
   * - By public transport
     - :func:`assign_trips` on an intermodal graph with a timetable
     - Passengers in every vehicle between every two stops, how full every route is, people walking to the stops

.. code-block:: python

   people = iduedu.assign_trips(walk, walk_trips, weight="length_meter", turn_cost=10)
   people.flow["08:00"]                      # people on every edge between 8 and 9

   roads = iduedu.assign_traffic(iduedu.add_road_capacity(drive), car_trips)
   roads.saturation["08:00"]                 # flow divided by capacity

   city = iduedu.generate_timetable(intermodal)
   places = {"bus": 90, "trolleybus": 90, "tram": 170, "subway": 1200}
   feel = {"transfer_penalty": 5, "wait_weight": 1.5, "walk_weight": 2, "route_tolerance": 5}
   riders = iduedu.assign_trips(city, transit_trips, **feel, vehicle_capacity=places, crowding=1.8)
   riders.route_loads()["load"].unstack()    # routes by hours: share of the places taken

.. figure:: ../home/riders_day.webp
   :alt: Table of fourteen bus routes by hour, green when vehicles are empty and red when they are full

   Share of the places taken on the busiest section of the fourteen fullest routes, by hour. Central Saint Petersburg
   with made-up trips.

:func:`assign_trips` and :func:`assign_traffic` are experimental: their parameters and defaults can still change. They
were compared with published loads and counts of two cities (see below).

Inputs
------

The trips are one table with a row for every pair of places and departure time:

.. list-table::
   :header-rows: 1
   :widths: 20 80

   * - Column
     - Meaning
   * - ``origin``, ``destination``
     - Ids of graph nodes
   * - ``departure``
     - Start of the interval in which the trips leave: ``"08:00"``, a time or minutes after midnight. Without this
       column the trips are not split by time.
   * - ``trips``
     - People, or vehicles for :func:`assign_traffic`; fractions are fine

The trips of a row leave evenly during ``interval_min`` minutes. The default is ``period_min``, the length of the
periods of the result (60 minutes); a table by half-hours takes ``interval_min=30``. Other columns, such as the purpose
of the trip, stay in the result. Walks, car trips, and public transport trips go into separate tables, because each of
them uses its own graph.

A square matrix of daily trips and the share of every hour become such a table as follows:

.. code-block:: python

   nodes = iduedu.nearest_nodes(walk, zones)               # zones: a GeoDataFrame of points
   pairs = matrix.rename_axis(index="origin", columns="destination")    # zones by zones, trips per day
   pairs = pairs.stack().rename("trips").reset_index()
   pairs["origin"], pairs["destination"] = pairs["origin"].map(nodes), pairs["destination"].map(nodes)

   hours = pd.DataFrame({"departure": ["07:00", "08:00", "09:00"], "share": [0.2, 0.5, 0.3]})
   trips = pairs.merge(hours, how="cross")
   trips["trips"] *= trips.pop("share")

IduEdu does not estimate the trips. They come from a survey, from mobile phone data, or from a model based on
residents, jobs, and shops. `docs/city_day.py <https://github.com/IDUclub/IduEdu/blob/main/docs/city_day.py>`__ makes up
such a day from the buildings of Saint Petersburg with a gravity model; the maps and the table of routes on this page
show its result.

Cars need ``capacity``, the number of vehicles per hour that a road lets through in one direction.
:func:`add_road_capacity` takes it from the class of the road and the number of lanes. Public transport needs a
timetable, from GTFS or from :func:`generate_timetable`, and the places in one vehicle by mode or by route.

Method
------

**On foot.** Every trip takes the cheapest path. ``turn_cost`` and ``route_spread`` work as in
:doc:`realistic_walks`. A trip counts in the period in which it leaves.

**By car.** The time on a road grows with the number of vehicles on it:

.. math::

   t = t_0 \left(1 + \alpha \left(\frac{x}{c}\right)^\beta\right)

Here :math:`t_0` is the time on the empty road, :math:`x` the flow and :math:`c` the capacity in vehicles per hour,
:math:`\alpha = 0.15` and :math:`\beta = 4` (Bureau of Public Roads, 1964); ``alpha`` and ``beta`` can also differ from
road to road. Drivers change routes until nobody can save time, which is the user equilibrium (Sheffi, 1985). The
bi-conjugate Frank–Wolfe method (Mitradjieva and Lindberg, 2013) approaches it step by step and stops at the relative
distance ``gap``. With 0.0001 all drivers together could still save 0.01 % of their time.

**By public transport.** People leave every ``step_min`` minutes of the interval, walk to a stop, wait, and ride in the
vehicles of the timetable, so the load is known for every vehicle. A passenger counts in the hour when they pass an
edge, which can be later than the hour of departure.

By default everybody takes the route that arrives first. In practice a minute of waiting or walking feels longer than a
minute on board, and a transfer is unwelcome in itself. The following parameters set how long a trip feels, and people
then take the route that feels shortest:

.. list-table::
   :header-rows: 1
   :widths: 24 56 20

   * - Parameter
     - Meaning
     - Try first
   * - ``transfer_penalty``
     - Minutes that one transfer adds to the trip
     - 5
   * - ``wait_weight``
     - Minutes on board that feel as long as a minute of waiting
     - 1.5
   * - ``walk_weight``
     - Minutes on board that feel as long as a minute on foot
     - 2
   * - ``route_tolerance``
     - Routes that feel up to this many minutes longer than the best one are also taken; the closer to it, the more
       often
     - 5
   * - ``crowding``
     - Minutes in an empty vehicle that feel as long as a minute in a full one
     - 1.8

The first four values were chosen on the published loads of London and carry over to Zurich in part (see below). For
comparison, a review of 606 studies puts a minute of walking or waiting at 1.5 to 1.75 minutes on board (Wardman et al.,
2026). The value of ``crowding`` follows measurements in a metro: standing adds 26.5 % to the felt time and every
passenger per square metre another 11.9 % (Hörcher et al., 2017), which makes about 1.8 in a full vehicle. The
parameters affect only the choice of the route; ``cost`` in the result stays the real time.

Without ``vehicle_capacity`` vehicles take everybody, and the result shows the demand: a load of 1.5 means that half as
many places again are needed. With ``vehicle_capacity`` a vehicle takes only as many people as it has places, and the
others wait for the next one or choose another route. The choice then depends on the loads, and the loads depend on the
choice, so the trips are loaded repeatedly. Each time people take into account which vehicles were full before, until
fewer than one in a thousand changes the vehicle.

For one destination a single pass over the timetable, from the last vehicle to the first, finds the best continuation
from every stop at every moment. A second pass, forwards in time, moves the people of all origins along these routes and
splits them over the routes within ``route_tolerance`` (after Briem et al., 2017). The computing time therefore grows
mostly with the number of destinations.

.. figure:: ../home/riders_08.webp
   :alt: Map of central Saint Petersburg with transport lines from green to red at eight in the morning

   Public transport between 8 and 9: green lines are empty, red ones are full.

.. figure:: ../home/riders_13.webp
   :alt: The same map at one in the afternoon, mostly green and yellow

   The same lines between 13 and 14.

.. figure:: ../home/cars.webp
   :alt: Map of central Saint Petersburg with roads from green to red at eight in the morning

   Roads between 8 and 9: from free (green) to at capacity (red).

Outputs
-------

Both functions return :class:`TripFlows`:

- ``flow``, ``flow_uv`` and ``flow_vu``: tables of edges by periods, in both directions together and in each.
- ``trips``: the input with ``cost`` (minutes with waiting and traffic), ``served`` (the share that arrives) and
  ``boardings``.
- ``vehicles``: every vehicle between every two stops with its times, ``passengers`` and ``boarded``.
- :meth:`TripFlows.route_loads`: every route in every period, with the passengers, vehicles and places on its busiest
  section and ``load``, the share of places taken.
- ``time_uv``, ``time_vu``, ``saturation`` and ``convergence`` of car traffic.

On 16 threads the day of the pictures (18 hours, about 1.5 million rows in each of the two larger tables) takes 3 s on
foot (91 000 nodes), 7 s by car (4 300 nodes) and 10 s by public transport (101 000 nodes, 21 700 vehicle trips). With
the places in the vehicles, crowding and ``route_tolerance`` the trips are loaded twelve times, which takes 110 s.

How well it matches
-------------------

The checks below answer two separate questions. The test networks show whether the equilibrium of the cars is computed
correctly. London and Zurich show how close the calculated loads come to real ones.

**Test networks for cars.** Traffic assignment is usually checked on networks with published equilibrium flows
(Transportation Networks for Research). With the parameters given for every road, ``gap=1e-5`` gives:

.. list-table::
   :header-rows: 1
   :widths: 28 18 18 18 18

   * - Network
     - Roads
     - Time, s
     - Difference of flows
     - Excess of the objective
   * - Sioux Falls
     - 76
     - 0.1
     - 0.06 %
     - 0.00005 %
   * - Anaheim
     - 914
     - 0.02
     - 0.33 %
     - 0.0002 %
   * - Barcelona
     - 2522
     - 0.3
     - 0.22 %
     - 0.0001 %
   * - Winnipeg
     - 2836
     - 0.4
     - 0.58 %
     - 0.00005 %
   * - Chicago Sketch
     - 2950
     - 0.6
     - 0.04 %
     - 0.00005 %

The difference is the sum of absolute differences divided by the sum of all flows. In Winnipeg most of it comes from two
equally long ways around a block. Their time does not depend on the flow, so any split between them is an equilibrium.
On the roads with delays the difference is 0.08 %.

**London: rail.** Transport for London publishes an ordinary weekday, Saturday, and Sunday of 2019 in its rail network,
with the trips between all stations by quarter of an hour, the trains, and the passengers on every link (NUMBAT). We
rebuilt the trains from their frequencies and the running times from the published journey times, put the trips on them
(5.2 million on the weekday), and compared the passengers on 1070 links. The parameters of the section Method were
chosen on the weekday, and Saturday and Sunday check them:

.. list-table::
   :header-rows: 1
   :widths: 40 20 20 20

   * -
     - Weekday
     - Saturday
     - Sunday
   * - Difference of loads over the day, first arrival
     - 18 %
     - 19 %
     - 17 %
   * - Difference of loads over the day, with the parameters
     - 10 %
     - 13 %
     - 12 %
   * - Difference of loads hour by hour, first arrival
     - 22 %
     - 21 %
     - 21 %
   * - Difference of loads hour by hour, with the parameters
     - 15 %
     - 16 %
     - 16 %
   * - :math:`R^2` of the links over the day, with the parameters
     - 0.98
     - 0.96
     - 0.96

.. figure:: ../home/london.webp
   :alt: Calculated against published passengers on the links of the London rail network, and the busiest link by hour

   London rail, an ordinary weekday of 2019: calculated and published passengers.

With the parameters people board 1.62 trains per trip on the weekday; the published number is 1.53, and the first
arrival gives 2.02. In the morning peak direct trips take a median of 1.6 minutes longer than published, and trips with
one change 2.5 minutes longer. Most of the improvement comes from the price of a transfer and the weights of waiting and
walking. ``route_tolerance`` hardly changes the difference, because people of many stations and minutes are spread over
the lines anyway. It matters where few trips choose between almost equal routes.

This comparison has four limits. The length of the changes on foot was chosen on the same weekday. The published loads
are themselves an estimate from ticket data. One trip in six was left out because it uses National Rail stations outside
the data, and trams were left out because their frequencies are not published. The data contain no information on
crowding and full trains, so these parameters were not checked. The largest error is on the Overground to Watford, which
gets 2.5 times its published passengers, because the fast trains parallel to it are missing from the data. Without the
3 % of trips that are published to be over 12 minutes faster than any route in our network, it gets 1.4 times.

**Zurich: trams, buses, cars, and walks.** The city has passenger, traffic, and pedestrian counts for 2017, and
Switzerland publishes the trips of an average working day between 7978 zones by public transport, by car, by goods
vehicle, and on foot. We put these trips on the timetable of 19 September 2017 and on the streets of OpenStreetMap, with
the parameters found in London and nothing fitted to Zurich.

.. figure:: ../home/zurich.webp
   :alt: Calculated against counted passengers of trams and buses and calculated against counted cars in Zurich

   Zurich, 2017: every point is a section between two stops (left) or a street (right).

Trams and buses were compared on 1552 sections between neighbouring stops, each in one direction, with 882 000 trips a
day:

.. list-table::
   :header-rows: 1
   :widths: 52 24 24

   * -
     - First arrival
     - With the parameters
   * - Boardings, calculated to counted
     - 1.67
     - 1.01
   * - Passengers on the sections, calculated to counted
     - 0.92
     - 1.29
   * - Difference of loads
     - 42 %
     - 41 %
   * - Difference of loads with the totals made equal
     - 43 %
     - 29 %
   * - :math:`R^2` of the sections
     - 0.58
     - 0.87

The parameters of London give the right number of boardings and distribute the passengers over the network much closer
to the counts, but the calculated rides are too long, most of all on the buses of the suburbs. With ``walk_weight=1.5``
the passengers on the sections fall to 1.11 times the counts and the boardings to 0.85. :math:`R^2` stays between 0.84
and 0.87 with all the weights we tried except ``walk_weight=1``.

Cars were compared on 69 streets, with all vehicles in both directions:

.. list-table::
   :header-rows: 1
   :widths: 40 20 20 20

   * -
     - 7 to 8
     - 12 to 13
     - 17 to 18
   * - Vehicles, calculated to counted
     - 0.94
     - 0.97
     - 0.96
   * - Difference
     - 35 %
     - 32 %
     - 35 %
   * - :math:`R^2` of the streets
     - 0.48
     - 0.57
     - 0.52

The total traffic is within 6 % of the counts, while the differences on single streets add up to a third of it. If
drivers ignored the delays, the difference between 17 and 18 would be 39 %. The official Swiss model, which was
calibrated on traffic counts, differs by 21 % on the same streets and at the same hour. Our calculation has no traffic
lights, no delays at turns, and only rough capacities by road class.

Pedestrians were compared at 22 places with counters. The rank correlation with the counts is 0.5 (95 % interval 0.2 to
0.7), and the total is 0.8 of the counts; two thirds of the calculated pedestrians at these places are on the way to a
stop. The places are too few to choose parameters, and :doc:`realistic_walks` compares more cities.

The Swiss trips are themselves an estimate, partly fitted to counts. They are given for the whole day, and we
distributed them over the hours in proportion to the counts. The streets are those of 2026. The flows are therefore
suited to comparing variants and finding the busiest places; numbers for a single street or route need a check against
local counts.

Functions
---------

.. autosummary::
    :toctree: ../api/generated
    :nosignatures:

    assign_trips
    assign_traffic
    add_road_capacity
    TripFlows

Limitations
-----------

- The way of travelling is fixed by the input tables: a jam does not move people from cars to the metro, and a full bus
  does not move people to cars.
- People know the timetable and how full the vehicles usually are; delays are not modelled. Waiting at a stop is not
  limited.
- With ``vehicle_capacity`` single vehicles can end up slightly above their places; a warning appears when the excess is
  more than 0.5 % of the passengers. With ``crowding`` and ``route_tolerance`` the loads settle in about half as many
  loadings.
- Every period of car traffic is solved separately, so a queue from 8 to 9 does not pass on to the next hour. Traffic
  lights and delays at turns are not modelled, and traffic jams do not slow down buses.
- Trips are given by departure; arrival deadlines are not supported.
- Capacities by road class are rough and should be replaced with measured ones where these exist.

References
----------

- Briem, L., Buck, S., Ebhart, H., Mallig, N., Strasser, B., Vortisch, P., Wagner, D. and Zündorf, T. (2017). `Efficient
  traffic assignment for public transit networks <https://drops.dagstuhl.de/opus/volltexte/2017/7610>`__. *16th
  International Symposium on Experimental Algorithms (SEA 2017)*.
- Hörcher, D., Graham, D. J. and Anderson, R. J. (2017). `Crowding cost estimation with large scale smart card and
  vehicle location data <https://ideas.repec.org/a/eee/transb/v95y2017icp105-125.html>`__. *Transportation Research
  Part B*, 95, 105–125.
- Wardman, M., Murphy, P., Ojeda-Cabral, M., Mitrani, A., Neki, K. and Humphreys, R. M. (2026). `Value of time
  multipliers for walk time, wait time, service headway, displacement time, reliability and congested travel time
  <https://eprints.whiterose.ac.uk/id/eprint/239301/>`__. *Transportation Research Part A*, 207.
- Swiss Federal Office for Spatial Development ARE (2020). `Verkehrsmodellierung im UVEK, data of 2017
  <https://doi.org/10.5281/zenodo.3834830>`__. CC BY 4.0.
- City of Zurich. `Passengers of the VBZ <https://data.stadt-zuerich.ch/dataset/vbz_fahrgastzahlen_ogd>`__, `traffic
  counts by hour <https://data.stadt-zuerich.ch/dataset/sid_dav_verkehrszaehlung_miv_od2031>`__ and `counts of
  pedestrians and cyclists <https://data.stadt-zuerich.ch/dataset/ted_taz_verkehrszaehlungen_werte_fussgaenger_velo>`__.
- Transport for London. `NUMBAT: rail demand of a typical day <https://crowding.data.tfl.gov.uk/>`__.
  Powered by TfL Open Data.
- Transportation Networks for Research Core Team. `Transportation Networks for Research
  <https://github.com/bstabler/TransportationNetworks>`__.
- Bureau of Public Roads (1964). *Traffic Assignment Manual*. U.S. Department of Commerce.
- MATSim. `Capacities by OpenStreetMap road class
  <https://github.com/matsim-org/matsim-libs/blob/main/contribs/osm/src/main/java/org/matsim/contrib/osm/networkReader/LinkProperties.java>`__.
- Mitradjieva, M. and Lindberg, P. O. (2013). The stiff is moving: conjugate direction Frank–Wolfe methods with
  applications to traffic assignment. *Transportation Science*, 47(2), 280–293.
- Sheffi, Y. (1985). *Urban Transportation Networks: Equilibrium Analysis with Mathematical Programming Methods*.
  Prentice-Hall.

Example notebook
----------------

:doc:`../examples/trips_by_hour`
