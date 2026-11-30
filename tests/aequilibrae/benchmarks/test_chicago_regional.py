"""Chicago Regional TNTP validation."""

import numpy as np
import pytest

from .conftest import (
    CORES,
    ITERATIONS,
    METHODS,
    RGAP_TARGET,
    make_assignment,
    run_validation,
)
from .path_finding_benchmark import run_path_finding_search
from .route_choice_benchmark import ROUTE_CHOICE_ROUTING_CASES, run_route_choice_benchmark
from .skimming_benchmark import SKIMMING_CASES_WITH_LEFT_TURNS, run_skimming_benchmark

MODEL_STUB = "ChicagoRegional"
SET_COUNTS = (0, 1, 4, 8, 16)
LINKS_PER_SET = (1, 4, 16)


@pytest.fixture(scope="module")
def model_stub():
    return MODEL_STUB


@pytest.fixture(scope="module")
def model_folder(tntp_root):
    return tntp_root / "chicago-regional"


@pytest.fixture(scope="module")
def chicago_select_link_sample(tntp_network, tntp_block_centroid_flows):
    # Match the assignment graph's contraction and dead-end removal settings.
    graph = tntp_network.build_graph(
        "c", compact=True, remove_dead_ends=True, block_centroid_flows=tntp_block_centroid_flows
    )
    mapping = graph.mapping
    # Sample distinct compact links with a fixed seed. Larger cases reuse the smaller cases' links.
    sample = np.random.default_rng(902).choice(
        mapping.link_count, size=(max(SET_COUNTS), max(LINKS_PER_SET)), replace=False
    )
    # Use the first physical link in each sampled expansion to identify the selection.
    links = mapping.expansion_links[mapping.expansion_offsets[sample]]
    link_ids, directions = mapping.network.link_ids, mapping.network.directions
    return [[(int(link_ids[link]), int(directions[link])) for link in members] for members in links]


def chicago_select_links(sample, set_count, links_per_set=1):
    return {f"set_{set_id}": members[:links_per_set] for set_id, members in enumerate(sample[:set_count], start=1)}


@pytest.mark.parametrize("algorithm", METHODS)
@pytest.mark.parametrize("set_count", [0, 4], ids=["no-select-link", "4-select-link-sets"])
def test_chicago_regional(
    benchmark,
    tntp_network,
    tntp_matrix,
    tntp_reference,
    algorithm,
    model_stub,
    tntp_block_centroid_flows,
    chicago_select_link_sample,
    set_count,
):
    run_validation(
        benchmark,
        tntp_network,
        tntp_matrix,
        tntp_reference,
        model_stub,
        algorithm,
        block_centroid_flows=tntp_block_centroid_flows,
        select_links=chicago_select_links(chicago_select_link_sample, set_count),
    )


@pytest.mark.parametrize(
    ("set_count", "links_per_set"),
    [pytest.param(count, 1, id=f"{count}-sets") for count in SET_COUNTS]
    + [pytest.param(4, size, id=f"4-sets-{size}-links-each") for size in LINKS_PER_SET if size > 1],
)
def test_chicago_regional_select_link_scaling(
    benchmark,
    tntp_network,
    tntp_matrix,
    tntp_block_centroid_flows,
    chicago_select_link_sample,
    set_count,
    links_per_set,
):
    select_links = chicago_select_links(chicago_select_link_sample, set_count, links_per_set)

    def run_assignment():
        assignment = make_assignment(
            tntp_network, tntp_matrix, "bfw", block_centroid_flows=tntp_block_centroid_flows, select_links=select_links
        )
        assignment.execute(max_iterations=ITERATIONS, rgap=RGAP_TARGET, cores=CORES)

    benchmark(run_assignment)


@pytest.mark.parametrize("algorithm", ["dijkstra", "a_star"], ids=["dijkstra", "a_star"])
@pytest.mark.parametrize("turn_penalties", [False, True], ids=["without_turn_penalties", "with_turn_penalties"])
def test_chicago_regional_path_finding(
    benchmark, tntp_network, model_stub, model_folder, algorithm, turn_penalties, tntp_block_centroid_flows
):
    run_path_finding_search(
        benchmark,
        tntp_network,
        model_stub,
        model_folder,
        algorithm,
        turn_penalties,
        block_centroid_flows=tntp_block_centroid_flows,
    )


@pytest.mark.parametrize("routing_case", SKIMMING_CASES_WITH_LEFT_TURNS)
def test_chicago_regional_skimming(
    benchmark, tntp_network, model_stub, model_folder, routing_case, tntp_block_centroid_flows
):
    run_skimming_benchmark(
        benchmark, tntp_network, model_stub, model_folder, routing_case, block_centroid_flows=tntp_block_centroid_flows
    )


@pytest.mark.parametrize("algorithm", ["bfsle", "link-penalisation"])
@pytest.mark.parametrize("routing_case", ROUTE_CHOICE_ROUTING_CASES)
@pytest.mark.parametrize("a_star", [False, True], ids=["dijkstra", "a_star"])
def test_chicago_regional_route_choice_generation(
    benchmark, tntp_network, model_stub, model_folder, algorithm, routing_case, a_star, tntp_block_centroid_flows
):
    run_route_choice_benchmark(
        benchmark,
        tntp_network,
        model_stub,
        model_folder,
        algorithm,
        routing_case,
        a_star,
        block_centroid_flows=tntp_block_centroid_flows,
    )


@pytest.mark.parametrize("algorithm", ["bfsle", "link-penalisation"])
@pytest.mark.parametrize("routing_case", ROUTE_CHOICE_ROUTING_CASES)
@pytest.mark.parametrize("a_star", [False, True], ids=["dijkstra", "a_star"])
def test_chicago_regional_route_choice_table(
    benchmark, tntp_network, model_stub, model_folder, algorithm, routing_case, a_star, tntp_block_centroid_flows
):
    run_route_choice_benchmark(
        benchmark,
        tntp_network,
        model_stub,
        model_folder,
        algorithm,
        routing_case,
        a_star,
        block_centroid_flows=tntp_block_centroid_flows,
        table_only=True,
    )
