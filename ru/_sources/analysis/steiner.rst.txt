.. meta::
   :title: Group Steiner tree on a street network in Python
   :description: Connect groups of network nodes, such as parks or districts, at a low total cost: a fast approximate group Steiner tree or forest, and the shortest distances between groups of nodes.

Group Steiner tree
==================

.. currentmodule:: iduedu

Overview
--------

A group Steiner tree connects groups of network nodes at low total cost. For example, a group can contain the
entrances to a park. Any entrance can connect the park to the network, and travel between its entrances is free
in the model. The result is a forest if some groups cannot reach one another.

.. code-block:: python

   # houses: a GeoDataFrame of buildings in the CRS of the graph
   nodes = walk.nodes_gdf
   groups = {name: nodes.index[nodes.distance(house) < 30] for name, house in houses.geometry.items()}

   tree = iduedu.steiner_tree(walk, groups, weight="length_meter")
   tree.cost          # metres of streets that connect the houses
   tree.edges         # these streets, for a map

Inputs
------

Use :func:`steiner_tree` with an :class:`UrbanGraph` and a weight column such as ``time_min``. Use
:func:`steiner_tree_csr` with a square SciPy sparse matrix or array and node positions starting at zero.
For a line graph, represent each street edge by a matrix position and encode each turn penalty in the weight
of its arc.

Supply groups as a mapping from label to node ids, a sequence of groups numbered from zero, or a pandas Series
with node ids as its index and group labels as values. Repeated nodes within a group are allowed. Unknown nodes
and individual empty groups raise an error. With no groups, the result is empty and its cost is zero.

Method
------

The algorithm uses an undirected view of the graph. A one-way arc can be traversed in both directions. If several
arcs join the same endpoints, the cheapest one is used. Self-loops and non-finite sparse entries are ignored.
An explicitly stored zero is a valid arc.

For an urban graph, the function computes link costs from the same adjacency matrix as other routing functions.
It returns the cheapest original edge row for each selected pair of endpoints.

Overlapping groups are merged at zero cost. A single multi-source Dijkstra search assigns each reached node to its
nearest terminal. A scan of arcs between different groups keeps the cheapest connection for each pair of neighbouring
groups. Kruskal's algorithm selects a minimum spanning forest of those connections. The algorithm reconstructs a network
path for each selected link from the predecessor trees.

Outputs
-------

- ``links`` lists ``group_a``, ``group_b``, ``cost``, and ``path``, with zero-cost overlap links first and the
  remaining links in Kruskal order. A link for overlapping groups has a one-node path.
- ``edges`` contains the distinct edges used by the paths. For an urban graph the original edge rows and their
  index are preserved. For a sparse input the columns are ``u``, ``v``, and ``cost``.
- ``cost`` sums the weights of the distinct edges once, even when several paths share an edge.
- ``components`` is a Series indexed by group label, with consecutive ids starting at zero.

Directed routes between groups
------------------------------

Use :func:`group_distances_csr` to find routes between large cores before building corridors. The function runs
one search per origin group from all of its members. It respects arc directions and any turn restrictions
encoded as missing arcs in a line graph. The result gives the cheapest cost to each other group within the
inclusive cutoff and can include paths.

Functions
---------

.. autosummary::
    :toctree: ../api/generated

    SteinerTree
    steiner_tree
    steiner_tree_csr
    group_distances_csr

Limitations
-----------

The approximation costs at most twice the optimum on the undirected graph after contracting the groups, subject
to the routing kernel's float32 precision. Contraction assumes free travel between all members of a group, even
if they lie in separate parts of the original network. The approximation uses static, non-negative weights.
When different links share long sections, the returned paths store those sections for each link.

References
----------

- Mehlhorn, K. (1988). A faster approximation algorithm for the Steiner problem in graphs.
  *Information Processing Letters*, 27(3), 125–128. https://doi.org/10.1016/0020-0190(88)90066-X
- Kou, L., Markowsky, G., and Berman, L. (1981). A fast algorithm for Steiner trees.
  *Acta Informatica*, 15(2), 141–145. https://doi.org/10.1007/BF00288961

Example notebook
----------------

:doc:`../examples/steiner_tree`
