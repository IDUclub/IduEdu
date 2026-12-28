---
myst:
  html_meta:
    title: "IduEdu performance compared with OSMnx, Pyrosm and NetworKit"
    description: "Benchmarks of IduEdu: time and memory for building street and transit graphs and for computing travel-time matrices, compared with other Python libraries, with the data and the machine used."
---

# Performance

IduEdu 3 uses the compiled Rust extension ``iduedu._rust`` for Dijkstra searches on a cached compressed sparse
row matrix, including searches from several sources in parallel. The extension also reads and writes ``.osm.pbf``
files, merges street segments into edges between junctions, and computes network measures. The wheel ships the compiled
extension, so a new process needs no just-in-time compilation and no ``numba`` or ``llvmlite``.

The benchmarks compare IduEdu 3.4.0 with OSMnx and Pyrosm for street graphs, NetworKit, igraph, and rustworkx for
origin-destination matrices, and peartree for public-transport graphs from GTFS. Every figure shows the median of three
runs.

## Setup

| | |
| --- | --- |
| Machine | Intel Core i7-12700F (12 cores, 20 threads), Windows 11 |
| Python | 3.14.10; peartree in its own environment on Python 3.11.9 |
| Libraries | IduEdu 3.4.0, OSMnx 2.2.0, Pyrosm 0.29.1, NetworkX 3.7, NetworKit 11.3, igraph 1.0.0, rustworkx 0.18.1, peartree 0.6.4 |
| OSM data | Overpass responses of 26 November 2026, cached by each library after a warm-up call; Geofabrik extracts for the ``.osm.pbf`` runs |
| Runs | 25–29 November 2026, three attempts per measurement, medians shown |

## Street graphs

The benchmark builds walk and drive graphs for the bounding boxes of the urban cores of Helsinki, Saint Petersburg,
Moscow, London, Seoul, and New York. IduEdu and OSMnx read the same cached Overpass responses; IduEdu in pbf mode and
Pyrosm read the same local extract, and IduEdu reads the file anew in every attempt, as Pyrosm does. Both IduEdu and
OSMnx keep the largest connected component. Pyrosm does not simplify, so its graph is compared with the simplified graph
of IduEdu.

![Street graph construction time](https://raw.githubusercontent.com/IDUclub/IduEdu/assets/performance_build.png)

IduEdu builds simplified graphs **4.7–16 times faster than with OSMnx** and **1.9–19 times faster than with Pyrosm**.
The gain is largest for walking networks, which have the most segments to merge.

| City | Network | OSMnx, s | IduEdu, s | Pyrosm, s | IduEdu pbf, s |
| --- | --- | ---: | ---: | ---: | ---: |
| Helsinki | walk | 99.3 | 7.1 | 85.1 | 4.4 |
| Helsinki | drive | 20.7 | 3.0 | 13.6 | 2.6 |
| Saint Petersburg | walk | 103.3 | 7.5 | 37.7 | 4.5 |
| Saint Petersburg | drive | 10.1 | 1.8 | 4.7 | 1.6 |
| Moscow | walk | 164.4 | 11.9 | 64.2 | 7.2 |
| Moscow | drive | 20.1 | 3.0 | 9.3 | 2.9 |
| London | walk | 282.5 | 19.4 | 149.3 | 12.2 |
| London | drive | 106.3 | 16.0 | 48.7 | 14.7 |
| Seoul | walk | 137.7 | 8.6 | 51.7 | 5.1 |
| Seoul | drive | 52.0 | 11.1 | 18.8 | 10.0 |
| New York | walk | 208.4 | 13.8 | 94.8 | 10.8 |
| New York | drive | 75.6 | 14.3 | 32.2 | 12.6 |

The memory a graph takes is measured on the unsimplified graphs, where the libraries hold the same streets: the
deep size of the node and edge tables of an ``UrbanGraph`` with their geometry buffers, and of the NetworkX graph
with its attributes and geometries. An ``UrbanGraph`` is **7.3–11 times smaller than the OSMnx graph** and
**11–24 times smaller than the Pyrosm graph**. The tables keep one row per street segment, flag two-way edges,
and store numbers in columns.

![Graph size in memory](https://raw.githubusercontent.com/IDUclub/IduEdu/assets/performance_memory.png)

## Origin-destination matrices

The benchmark computes travel times on the Saint Petersburg intermodal graph using ``time_min``. The graph combines
walking and public transport and has 438,441 nodes and 623,313 directed edges. The origins are buildings drawn at random
(seed 42) and the destinations are the 911 schools of the city (rectangular matrices), or the same buildings on both
sides (square matrices). Every library gets the same nodes. The timings include object-to-node matching and, for the
other libraries, conversion to their graph format (1.4–1.6 s). IduEdu builds its matrix once beforehand (0.15 s).
IduEdu and NetworKit run on 12 threads. igraph and rustworkx run on one. A call is stopped after 120 s. The matrices of
all libraries agree to 0.0002 minutes.

![Origin-destination matrices](https://raw.githubusercontent.com/IDUclub/IduEdu/assets/performance_od.png)

| Origins × destinations | IduEdu, s | NetworKit, s | igraph, s | rustworkx, s |
| --- | ---: | ---: | ---: | ---: |
| 512 × 911 | 1.7 | 5.9 | 39.4 | 59.2 |
| 2,048 × 911 | 4.0 | 18.1 | > 120 | > 120 |
| 16,384 × 911 | 4.7 | 118.0 | | |
| 131,072 × 911 | 11.1 | > 120 at 32,768 | | |
| 512 × 512 | 1.7 | 5.8 | 40.5 | 60.7 |
| 4,096 × 4,096 | 12.3 | 33.9 | | |
| 16,384 × 16,384 | 56.8 | > 120 | | |

- **Rectangular matrices.** IduEdu is 3.2–25 times faster than NetworKit. With many more origins than destinations
  it searches backwards from the destinations (``od_matrix`` chooses the direction), so the time grows with the
  number of destinations, not of origins: 131,072 origins take 11 s.
- **Square matrices.** IduEdu is 2.6–5.7 times faster than NetworKit up to 16,384 × 16,384; 32,768 × 32,768
  stops at the memory limit of the run.
- **Cutoffs.** A ``cutoff`` stops every search at the given travel time (thin lines). On the square matrices a
  5-minute cutoff makes the call 44–146 times faster and a 60-minute cutoff 2.4–3.6 times faster; on the
  rectangular ones 4.7–130 and 1.7–3.2 times faster.

## Public transport from GTFS

IduEdu and peartree build public-transport graphs from the same trips between 07:00 and 09:00 on the busiest
service day in Helsinki (HSL), Saint Petersburg, Moscow, and London. The timings include reading the feed and
building the graph, and peak memory covers the whole process. Only IduEdu has results for New York, where it
merges nine feeds, because peartree does not read several feeds.

![GTFS graph construction](https://raw.githubusercontent.com/IDUclub/IduEdu/assets/performance_gtfs.png)

| City | Trips | IduEdu, s | peartree, s | IduEdu, GB | peartree, GB |
| --- | ---: | ---: | ---: | ---: | ---: |
| Helsinki | 4,077 | 22.1 | 77.1 | 4.6 | 9.0 |
| Saint Petersburg | 11,284 | 12.4 | 66.5 | 0.9 | 1.4 |
| Moscow | 19,861 | 19.9 | 134.4 | 2.5 | 6.7 |
| London | 20,642 | 35.9 | 219.4 | 5.9 | 13.4 |
| New York | 12,473 | 26.5 | — | 0.9 | — |

IduEdu builds the graphs 3.5–6.8 times faster with 1.6–2.7 times less peak memory. IduEdu's graphs include platforms,
route patterns, and boarding edges. They have more nodes and edges than peartree's graphs, which use one node per stop.

## Reading the numbers

- The benchmarks time complete calls using each library's defaults. The graph models differ in how they store
  data. An ``UrbanGraph`` uses tables, and a NetworkX graph uses Python objects.
- Overpass downloads are outside the street timings: every library reads cached responses.
- The measurements of IduEdu 2.x, made with its Numba kernels, are kept in the
  [repository history](https://github.com/IDUclub/IduEdu/blob/v2.4.2/docs/benchmarks.md).
