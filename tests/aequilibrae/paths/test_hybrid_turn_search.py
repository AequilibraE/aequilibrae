"""The hybrid turn search must find the costs of the full link-state search, with fewer states."""

import networkx as nx
import numpy as np
import pandas as pd
import pytest

from aequilibrae.matrix.cython.dense_matrix import DenseMatrix
from aequilibrae.routing import Network
from aequilibrae.routing.cython.aon import PreparedAoN
from aequilibrae.routing.cython.context import SelectLinkContext, SkimmingContext
from aequilibrae.routing.cython.workspaces import SearchWorkspace

from .routing_helpers import allocate_results, assert_state_tree, make_context, search


def make_pair(links, costs, turns, **options):
    """Build the full and hybrid contexts of links sorted by their starting node."""
    nodes = max(max(link) for link in links) + 1
    fs = np.r_[0, np.cumsum(np.bincount([a for a, _ in links], minlength=nodes))]
    heads = [b for _, b in links]
    return [make_context(fs, heads, costs, turns, use_hybrid=hybrid, **options) for hybrid in (False, True)]


def random_links(rng, kind):
    if kind == "multigraph":
        return [(a, b) for a in range(8) for b in range(8) for _ in range(2) if rng.random() < 0.2]
    if kind == "tree":
        streets = [(int(rng.integers(0, i)), i) for i in range(1, 14)]
        streets += [tuple(int(i) for i in rng.choice(14, 2, replace=False)) for _ in range(3)]
    else:
        streets = list(nx.convert_node_labels_to_integers(nx.grid_2d_graph(5, 5)).edges)
    return sorted(link for a, b in streets for link in ((a, b), (b, a)) if rng.random() < 0.93)


def random_neighbours(rng, links):
    """Physical neighbours as compression leaves them, some of which do not lead back to the link's tail."""
    first, last = np.array([b for _, b in links]), np.array([a for a, _ in links])
    for i, (a, b) in enumerate(links):
        if rng.random() < 0.3:
            first[i], last[i] = 100 + 2 * i, 101 + 2 * i
            if (b, a) in links:
                back = links.index((b, a))
                first[back], last[back] = last[i], first[i]
    odd = rng.random(len(links)) < 0.05
    first[odd] = last[rng.integers(len(links), size=odd.sum())]
    return first, last


@pytest.mark.parametrize("kind", ["multigraph", "tree", "grid"])
@pytest.mark.parametrize("allow_uturns", [False, True])
@pytest.mark.parametrize("compressed", [False, True])
def test_same_costs_as_link_states_on_random_networks(kind, allow_uturns, compressed):
    rng = np.random.default_rng(1)
    for case in range(60):
        links = random_links(rng, kind)
        turn_share, ban_share = rng.choice([0.01, 0.05, 0.2, 0.6]), rng.choice([0, 0.5, 1])
        turns = {
            (i, j): np.inf if rng.random() < ban_share else float(rng.integers(0, 6))
            for i, (_, via) in enumerate(links)
            for j, (tail, _) in enumerate(links)
            if via == tail and rng.random() < turn_share
        }
        first, last = random_neighbours(rng, links) if compressed else np.array(links).T[::-1]
        costs = rng.integers(0, 4, len(links)) if rng.random() < 0.5 else rng.uniform(0.1, 5, len(links))
        costs = np.where(rng.random(len(links)) < 0.03, np.inf, costs)
        full, hybrid = make_pair(
            links,
            costs,
            turns,
            allow_uturns=allow_uturns,
            blocked_centroid_count=int(rng.integers(0, 4)),
            first_nodes=first,
            last_nodes=last,
        )
        results = allocate_results(hybrid)
        workspace = SearchWorkspace(hybrid.node_count, hybrid.state_count, ["4ary", "pairing", "std"][case % 3])
        for origin in range(full.node_count):
            targets = rng.integers(full.node_count, size=2) if rng.random() < 0.3 else None
            reference = search(full, origin)
            search(hybrid, origin, targets, results, workspace)
            assert_state_tree(hybrid, results)
            for node in range(full.node_count):
                if targets is None or node in targets or results.reachable_to(node):
                    assert results.path_cost_to(node) == pytest.approx(reference.path_cost_to(node))
                path = results.path_links_to(node).tolist()
                moves = list(zip(path[:-1], path[1:], strict=True))
                assert allow_uturns or all(pair in turns or first[pair[1]] != last[pair[0]] for pair in moves)
                if path:
                    penalty = sum(turns.get(pair, 0) for pair in moves)
                    assert results.path_turn_cost_to(node) == pytest.approx(penalty)
                    assert results.path_cost_to(node) == pytest.approx(hybrid.costs[path].sum() + penalty)


@pytest.mark.parametrize("allow_uturns, expected", [(False, [0, 1, 3, 5, 7, 8, 9, 6, 4, 2]), (True, [0, 1, 3, 4, 2])])
def test_turnaround_far_from_the_banned_turn(allow_uturns, expected):
    links = [(0, 1), (1, 2), (2, 3), (2, 4), (4, 2), (4, 5), (5, 4), (5, 6), (6, 7), (7, 5)]
    _, context = make_pair(links, np.ones(len(links)), {(1, 2): np.inf}, allow_uturns=allow_uturns)
    np.testing.assert_array_equal(search(context, 0).path_links_to(3), expected)


def test_network_without_links():
    context = make_context([0, 0], [], [], {}, allow_uturns=False, use_hybrid=True)
    assert search(context, 0).path_cost_to(0) == 0


def test_one_restriction_adds_few_states():
    links = sorted(nx.convert_node_labels_to_integers(nx.grid_2d_graph(20, 20)).to_directed().edges)
    costs = np.random.default_rng(5).uniform(1, 2, len(links))
    ban = {(links.index((21, 22)), links.index((22, 23))): np.inf}
    _, hybrid = make_pair(links, costs, ban, allow_uturns=False)
    assert search(hybrid, 0).settled_count < 1.1 * hybrid.node_count


def test_outputs_use_the_links_of_shared_states():
    _, context = make_pair([(0, 1), (0, 2), (1, 3), (2, 3)], np.array([10.0, 1, 1, 1]), {})
    trips = np.zeros((4, 4))
    trips[0, 3] = 5
    skims = SkimmingContext(4, link_fields={"distance": np.array([10.0, 20, 30, 40])})
    selection = SelectLinkContext(4, {"last": [3]})
    prepared = PreparedAoN(context, DenseMatrix.from_dict({"trips": trips}), skimming=skims, selected_links=selection)
    output = prepared.run(prepared.make_outputs())
    np.testing.assert_array_equal(output.loading.link_loads[:, 0], [0, 5, 0, 5])
    np.testing.assert_array_equal(output.select_link.loading.link_loads[0], output.loading.link_loads)
    assert output.skimming.matrices["distance"][0, 3] == 60


@pytest.mark.parametrize("restrictions, hybrid", [(1, True), (400, False)])
def test_graphs_use_the_hybrid_search_while_restrictions_are_few(restrictions, hybrid):
    streets = np.array(nx.convert_node_labels_to_integers(nx.grid_2d_graph(10, 10)).edges) + 1
    links = pd.DataFrame({"a_node": streets[:, 0], "b_node": streets[:, 1], "direction": 0, "time": 1.0})
    links["link_id"] = np.arange(len(links)) + 1
    ends = np.r_[streets, streets[:, ::-1]]
    turns = [(a, b, d, 0.5) for a, b in ends for c, d in ends if b == c and a != d]
    turns = pd.DataFrame(turns, columns=["from_node", "via_node", "to_node", "penalty"])
    network = Network(links, centroids=np.arange(1, 101), turn_restrictions=turns.sample(restrictions, random_state=1))
    assert network.build_graph("c", cost="time", block_centroid_flows=False).routing.use_hybrid == hybrid
