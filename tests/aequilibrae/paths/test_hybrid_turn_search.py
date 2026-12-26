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
        links = [(a, b) for a in range(8) for b in range(8) for _ in range(2) if rng.random() < 0.15]
        return links or [(0, 1)]
    if kind == "tree":  # Dead ends and few cycles, where turning around takes long detours.
        streets = [(int(rng.integers(0, i)), i) for i in range(1, 14)]
        streets += [tuple(int(i) for i in rng.choice(14, 2, replace=False)) for _ in range(3)]
    else:
        streets = list(nx.convert_node_labels_to_integers(nx.grid_2d_graph(5, 5)).edges)
    return sorted(link for a, b in streets for link in ((a, b), (b, a)) if rng.random() < 0.93)


def random_costs(rng, size):
    # Whole numbers, zero included, give ties; the others do not.
    costs = [rng.integers(0, 4, size).astype(float), rng.uniform(0.1, 5, size)][rng.integers(2)]
    if rng.random() < 0.2:
        costs[rng.random(size) < 0.1] = np.inf
    return costs


def random_neighbours(rng, links):
    """Physical neighbours as compression leaves them, some of which do not lead back to the link's tail."""
    first, last = np.array([b for _, b in links]), np.array([a for a, _ in links])
    inside = len(links) * 2
    for i, (a, b) in enumerate(links):
        if rng.random() < 0.3:
            first[i], last[i] = inside, inside + 1
            if (b, a) in links and rng.random() < 0.8:
                back = links.index((b, a))
                first[back], last[back] = inside + 1, inside
            inside += 2
    odd = rng.random(len(links)) < 0.05
    first[odd] = last[rng.integers(len(links), size=odd.sum())]
    return first, last


def assert_legal_path(context, turns, neighbours, results, origin, destination):
    first_nodes, last_nodes = neighbours
    links = results.path_links_to(destination)
    node, penalty = origin, 0.0
    for i, link in enumerate(links):
        assert context.tails[link] == node
        assert i == 0 or node >= context.blocked_centroid_count or node == origin
        node = context.heads[link]
        if i == 0:
            continue
        pair = int(links[i - 1]), int(link)
        if pair in turns:
            penalty += turns[pair]
        elif not context.allow_uturns:
            assert first_nodes[link] != last_nodes[links[i - 1]]
    assert node == destination
    assert results.path_cost_to(destination) == pytest.approx(context.costs[links].sum() + penalty)
    assert results.path_turn_cost_to(destination) == pytest.approx(penalty)


@pytest.mark.parametrize("kind", ["multigraph", "tree", "grid"])
@pytest.mark.parametrize("allow_uturns", [False, True])
@pytest.mark.parametrize("compressed", [False, True])
@pytest.mark.parametrize("heap", ["4ary", "pairing", "std"])
def test_same_costs_as_link_states_on_random_networks(kind, allow_uturns, compressed, heap):
    rng = np.random.default_rng([len(kind), allow_uturns, compressed, len(heap)])
    for _ in range(40):
        links = random_links(rng, kind)
        turn_share, ban_share = rng.choice([0.01, 0.05, 0.2, 0.6]), rng.choice([0, 0.5, 1])
        turns = {
            (i, j): np.inf if rng.random() < ban_share else float(rng.integers(0, 6))
            for i, (_, via) in enumerate(links)
            for j, (tail, _) in enumerate(links)
            if via == tail and rng.random() < turn_share
        }
        options = {"allow_uturns": allow_uturns, "blocked_centroid_count": int(rng.integers(0, 4))}
        neighbours = random_neighbours(rng, links) if compressed else np.array(links).T[::-1]
        options["first_nodes"], options["last_nodes"] = neighbours
        full, hybrid = make_pair(links, random_costs(rng, len(links)), turns, **options)
        reference, results = allocate_results(full), allocate_results(hybrid)
        workspace = SearchWorkspace(hybrid.node_count, hybrid.state_count, heap=heap)

        for origin in range(full.node_count):
            search(full, origin, results=reference)
            expected = [reference.path_cost_to(node) for node in range(full.node_count)]
            search(hybrid, origin, results=results, workspace=workspace)
            assert_state_tree(hybrid, results)
            assert results.exhausted
            np.testing.assert_allclose([results.path_cost_to(node) for node in range(full.node_count)], expected)
            for node in np.flatnonzero(np.isfinite(expected)):
                assert_legal_path(hybrid, turns, neighbours, results, origin, node)

            target = int(rng.integers(full.node_count))
            search(hybrid, origin, target, results, workspace)
            assert_state_tree(hybrid, results)
            assert results.path_cost_to(target) == pytest.approx(expected[target])


@pytest.mark.parametrize("allow_uturns, expected", [(False, [0, 1, 3, 5, 7, 8, 9, 6, 4, 2]), (True, [0, 1, 3, 4, 2])])
def test_turnaround_far_from_the_banned_turn(allow_uturns, expected):
    # The way round a ban at node 1 is a loop three links away, which leads back through settled nodes.
    links = [(0, 1), (1, 2), (2, 3), (2, 4), (4, 2), (4, 5), (5, 4), (5, 6), (6, 7), (7, 5)]
    for context in make_pair(links, np.ones(len(links)), {(1, 2): np.inf}, allow_uturns=allow_uturns):
        results = search(context, 0)
        np.testing.assert_array_equal(results.path_links_to(3), expected)
        assert results.path_cost_to(3) == len(expected)
        assert_state_tree(context, results)


def test_one_restriction_adds_few_states():
    links = sorted(nx.convert_node_labels_to_integers(nx.grid_2d_graph(20, 20)).to_directed().edges)
    costs = np.random.default_rng(5).uniform(1, 2, len(links))
    ban = {(links.index((21, 22)), links.index((22, 23))): np.inf}
    full, hybrid = make_pair(links, costs, ban, allow_uturns=False)
    reference, results = search(full, 0), search(hybrid, 0)
    assert reference.settled_count > 3 * full.node_count
    assert results.settled_count < 1.1 * full.node_count


def test_new_costs_keep_the_labels():
    links = [(0, 1), (0, 2), (1, 3), (2, 3)]
    _, context = make_pair(links, np.array([10.0, 1, 1, 1]), {})
    np.testing.assert_array_equal(search(context, 0).path_links_to(3), [1, 3])
    other = context.with_costs(np.array([1.0, 10, 1, 1]))
    assert other.use_hybrid
    np.testing.assert_array_equal(search(other, 0).path_links_to(3), [0, 2])

    full, _ = make_pair(links, np.array([10.0, 1, 1, 1]), {})
    assert not full.with_costs(np.ones(4)).use_hybrid


def test_outputs_use_the_links_of_shared_states():
    links = [(0, 1), (0, 2), (1, 3), (2, 3)]
    _, context = make_pair(links, np.array([10.0, 1, 1, 1]), {})
    trips = np.zeros((4, 4))
    trips[0, 3] = 5
    demand = DenseMatrix.from_dict({"trips": trips})
    skims = SkimmingContext(4, link_fields={"distance": np.array([10.0, 20, 30, 40])}, cost_name="cost")
    prepared = PreparedAoN(context, demand, skimming=skims, selected_links=SelectLinkContext(4, {"last": [3]}))
    output = prepared.run(prepared.make_outputs())
    np.testing.assert_array_equal(output.loading.link_loads[:, 0], [0, 5, 0, 5])
    np.testing.assert_array_equal(output.select_link.loading.link_loads[0], output.loading.link_loads)
    assert output.skimming.matrices["distance"][0, 3] == 60
    assert output.skimming.matrices["cost"][0, 3] == 2


@pytest.mark.parametrize("restrictions, hybrid", [(1, True), (400, False)])
def test_graphs_use_the_hybrid_search_while_restrictions_are_few(restrictions, hybrid):
    streets = np.array(nx.convert_node_labels_to_integers(nx.grid_2d_graph(10, 10)).edges) + 1
    links = pd.DataFrame({"link_id": np.arange(len(streets)) + 1, "a_node": streets[:, 0], "b_node": streets[:, 1]})
    links = links.assign(direction=0, time=np.random.default_rng(2).uniform(1, 2, len(links)))
    ends = np.r_[streets, streets[:, ::-1]]
    turns = [(a, b, d) for a, b in ends for c, d in ends if b == c and a != d]
    turns = pd.DataFrame(turns, columns=["from_node", "via_node", "to_node"]).sample(restrictions, random_state=1)
    network = Network(links, centroids=np.arange(1, 101), turn_restrictions=turns.assign(penalty=0.5))
    graph = network.build_graph("c", cost="time", skimming=["time"], block_centroid_flows=False)
    assert graph.has_turn_restrictions
    assert graph.routing.use_hybrid == hybrid
