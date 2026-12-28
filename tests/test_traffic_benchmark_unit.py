"""Sioux Falls from Transportation Networks for Research, github.com/bstabler/TransportationNetworks.

The network is from LeBlanc et al. (1975).
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from iduedu import UrbanGraph, assign_traffic
from tests.factories import CRS, _edges, _nodes

pytestmark = pytest.mark.unit


def test_sioux_falls_equilibrium():
    reference = json.loads((Path(__file__).parent / "data" / "sioux_falls.json").read_text(encoding="utf-8"))
    demand = np.asarray(reference["od_matrix"])
    coords = {node: (float(i % 6), float(i // 6)) for i, node in enumerate(range(1, len(demand) + 1))}
    rows = [
        {"u": u, "v": v, "capacity": capacity, "time_min": minutes} for u, v, capacity, minutes in reference["links"]
    ]
    edges = _edges(coords, rows)
    graph = UrbanGraph(_nodes(coords), edges, is_directed=True, is_multigraph=False, crs=CRS)
    origin, destination = demand.nonzero()
    trips = pd.DataFrame({"origin": origin + 1, "destination": destination + 1, "trips": demand[origin, destination]})

    gap = 1e-6
    result = assign_traffic(graph, trips, gap=gap, max_iterations=2000)
    assert result.convergence["gap"].iloc[0] <= gap
    assert result.trips["served"].eq(1).all()
    flow = result.flow_uv.iloc[:, 0].to_numpy()
    published = np.asarray(reference["published_flows"])
    assert (flow >= 0).all()
    assert (np.abs(flow - published) <= np.maximum(10.0, 0.001 * published)).all()

    outflow = np.bincount(edges["u"] - 1, weights=flow, minlength=len(demand))
    inflow = np.bincount(edges["v"] - 1, weights=flow, minlength=len(demand))
    np.testing.assert_allclose(outflow - inflow, demand.sum(axis=1) - demand.sum(axis=0), rtol=0, atol=1e-6)

    # The objective integrates the BPR cost along each link, with alpha 0.15 and beta 4.
    objective = flow @ (edges["time_min"] * (1 + 0.15 / 5 * (flow / edges["capacity"]) ** 4))
    assert objective / 1e5 == pytest.approx(reference["published_objective_1e5"], rel=1e-5)
